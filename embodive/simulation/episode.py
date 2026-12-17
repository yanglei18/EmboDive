"""The v6 worker. Keep the spawned process, two control threads and one shared camera."""
from copy import copy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Thread
from time import monotonic as now
from types import SimpleNamespace

from .libero_pro import inputs, reset
from .runtime import environment


class Limit(Exception):
    pass


def worker(conn, settings, key, launch, mode, benchmark="libero_pro"):
    try:
        # No request is made until the simulator, hashes and first view are ready.
        from .runtime import configure_backend
        portable = mode in ("smoke", "demo")
        configure_backend(portable)
        if benchmark == "libero":
            from ..adapters import libero
            root, loader = libero.checkout(settings), libero.inputs
        elif benchmark == "libero_pro":
            root, loader = settings.data_root / "PRO", inputs
        else:
            raise ValueError("Unsupported LIBERO environment")
        row, bddl, start, matched = loader(settings, key, portable=portable)
        with environment(root, portable=portable) as (control_env, renderer):
            with TemporaryDirectory(prefix="embodive-views-") as folder:
                outcome = simulate(conn, key, row, bddl, start, control_env, settings,
                                   Path(folder), launch, mode)
                outcome.update(renderer=renderer, calibration_match=matched)
        conn.send(("result", outcome))
    except Exception as exc:
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        conn.close()


def simulate(conn, key, row, bddl, start, control_env, settings, folder, launch, mode):
    import cv2
    import numpy as np
    from ..perception import vision

    vision.load_calibration(settings.calibration)
    from ..perception.camera import Camera, capture
    from ..control import libero
    from ..core import EmboDiveAgent
    from ..effects.async_monitor import EffectMonitor, CarryCamera
    from .monitor import PendingMonitor
    from .states import proprio

    cap = row["cap"]
    t0 = now()
    env, obs, initial = reset(control_env, row, bddl, start, portable=mode in ("smoke", "demo"))
    effect_camera = None
    try:
        text = row.get("task_instruction", env.language_instruction)
        reset_end = now()
        ee = proprio(obs)
        begin = ee[0].copy()
        zref = float(begin[2]-.22)
        views, trace, stream_events = [], [], []
        cv = Condition()
        arm = SimpleNamespace(scene=SimpleNamespace(env=env), pending=True)
        monitor = PendingMonitor(arm)
        env.sim.step = monitor.sample
        finish, job, failed, done_at = False, None, None, None

        def snapshot(copier):
            with cv:
                return len(trace), copier(env.sim.data._data), ee[0].copy()

        effect_camera = CarryCamera(lambda: Camera(SimpleNamespace(env=env), 900, 720),
                                    capture, snapshot, zref)

        def observe(shift=(0.,0.), distance=1.25):
            start_capture = now()
            with cv:
                k = len(trace)
                data = copy(env.sim.data._data)
            frame = effect_camera.observe(data, shift, distance)
            rgb, d, z, f, xy = frame
            file = f"view-{len(views):02}.jpg"
            if not cv2.imwrite(str(folder / file), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise OSError("Failed to encode the temporary RGB view")
            views.append(dict(step=k, file=file, rgb_sha=sha256(rgb.tobytes()).hexdigest(),
                              depth_sha=sha256(d.tobytes()).hexdigest(), xy=xy, z=z, f=f,
                              wall_s=now()-start_capture))
            return frame

        # A stationary, pre-command RGB-D frame. All capture and preprocessing time is recorded.
        frame = observe()
        specialized = libero.uses_bowl_transfer(text)
        visual, center, candidate_count = libero.scan(frame, specialized)
        agent = EmboDiveAgent()
        height = float(begin[2]) + .015
        effects = EffectMonitor(frame, effect_camera, lambda: len(trace), cap)
        ready = now()
        conn.send(("instruction", text))
        event, epoch, _ = conn.recv()
        if event != "start":
            raise RuntimeError("Expected planning start")
        if mode == "smoke":
            # Exercise the pipe and parser without taking a task action or reading success.
            event, _, value = conn.recv()
            if (event, value) != ("done", "NONE"):
                raise RuntimeError("Unexpected synthetic response")
            if not np.isfinite(frame[1]).all() or frame[0].shape != (720, 900, 3):
                raise ValueError("Invalid first RGB-D observation")
            return dict(mode="smoke", key=key,
                        route="transfer" if specialized else "general",
                        source_state_sha=row["source_state_sha"],
                        settled_state_sha=initial, expected_state_sha=row["state_sha"],
                        settled_match=initial == row["state_sha"], views=len(views),
                        first_rgb_sha=views[0]["rgb_sha"], candidates=candidate_count,
                        synthetic_sse=True, task_actions=0)
        target = generated = None

        def clock():
            nonlocal ee, finish, job, failed, done_at
            deadline = epoch + .05
            grip = -1.
            try:
                while True:
                    with cv:
                        cv.wait_for(lambda: finish, timeout=max(0.,deadline-now()))
                        if finish:
                            return
                        preview = pending_command() if arm.pending else None
                        if not arm.pending and job is None and preview is None and offset==len(trace):
                            cv.notify_all()
                            cv.wait_for(lambda: job is not None or finish, timeout=.016)
                            if finish:
                                return
                        phase, cmd = preview or job or ("observe_hold",np.r_[np.zeros(6),grip])
                        if len(cmd) != 7 or not np.isfinite(cmd).all():
                            raise ValueError("Invalid robot command")
                        grip = float(cmd[-1])
                        issued = now()
                        out, _, success, _ = env.step(cmd)
                        ee = proprio(out)
                        n = len(trace)+1
                        trace.append(dict(step=n, phase=phase, cmd=cmd, ee=ee, issued=issued-epoch,
                                          returned=now()-epoch, moved_m=float(np.linalg.norm(ee[0]-begin))))
                        if success and done_at is None:
                            done_at = n
                        job = None
                        if n == cap:
                            finish = True
                        cv.notify_all()
                        if finish:
                            return
                        deadline = max(deadline+.05, issued+.048)
            except BaseException as e:
                with cv:
                    failed, finish = e, True
                    cv.notify_all()

        def step(phase, cmd):
            nonlocal job
            with cv:
                if finish:
                    raise Limit()
                job = (phase, cmd)
                cv.wait_for(lambda: job is None or finish)
                if finish:
                    raise Limit()
                return ee

        def pending_command():
            nonlocal target, generated, offset
            while conn.poll():
                event, ts, value = conn.recv()
                stream_events.append(dict(event=event, arrival=ts-epoch, consumed=now()-epoch,
                                          step=len(trace), value=value))
                agent.receive(event, value)
                if event == "done":
                    generated, offset = ts-epoch, len(trace)
                    arm.pending = False
                    return None
                if agent.preview_source is not None:
                    target = libero.focus(visual, specialized, agent.preview_source)
            return libero.preview(ee, center if target is None else target, height, target is not None)

        offset = 0
        worker = Thread(target=clock,daemon=True)
        worker.start()
        try:
            with cv:
                cv.wait_for(lambda: agent.reply is not None or finish)
                if finish:
                    raise Limit()
            skills = libero.LiberoSkills(text, specialized, visual, ee, step, observe, effects)
            stop = agent.run(skills.execute)
        except Limit:
            stop = "limit"
        finally:
            with cv:
                finish = True
                cv.notify_all()
            worker.join()
        if failed:
            raise failed
        official = bool(env.check_success())
        end = now()
        wall = end-epoch
        n = len(trace)
        def first_time(test, field="issued"):
            return next((a[field] for a in trace if test(a)),None)
        def arrival(ev):
            return next((s["arrival"] for s in stream_events if s["event"]==ev),None)
        def intervals(phases):
            return sum(max(0.,min(generated or wall,trace[i+1]["issued"] if i+1<n else wall)-a["issued"])
                       for i,a in enumerate(trace) if a["phase"] in phases and np.linalg.norm(a["cmd"][:3])>1e-6)
        result = dict(key=key,suite=row["suite"],kind=row["kind"],index=row.get("index",0),cap=cap,seed=2026,
                      steps=n,official_step=n,official=official,
                      stop=stop,first_done=done_at,sim_s=n/20,wall_s=wall,full_wall_s=end-launch,
                      reset_s=reset_end-t0,startup_s=t0-launch,observation_s=ready-reset_end,
                      dispatch_s=epoch-ready,request_s=generated,operation_s=arrival("op"),
                      source_s=arrival("source"),first_useful_s=(arrival("op") if agent.operation in
                         ("ON_SWITCH","OFF_SWITCH") else arrival("source")) or generated,
                      first_action_s=first_time(lambda a:np.linalg.norm(a["cmd"][:3])>1e-6),
                      first_motion_s=first_time(lambda a:a["moved_m"]>=.001,"returned"),
                      first_target_action_s=first_time(lambda a:a["phase"]=="preview_target"),
                      overlap_s=intervals(("preview_center","preview_target")),
                      target_overlap_s=intervals(("preview_target",)),
                      preview_steps=offset,hz=n/wall,pre_contacts=monitor.contacts,views=len(views),
                      physics_overlap_s=sum(max(0.,min(generated or wall,a["returned"])-a["issued"]) for a in trace),
                      success_s=wall if official else None)
        effects.end()
        result.update(mode=mode, physical_effects=True, settled_match=initial == row["state_sha"],
                      corrections=sum(e["event"] == "correction" for e in effects.events),
                      first_rgb_sha=views[0]["rgb_sha"],
                      final_state_sha=sha256(env.get_sim_state().tobytes()).hexdigest())
        if mode == "demo":
            result["demo_success"] = result.pop("official")
            result.pop("official_step")
        return result
    finally:
        try:
            if effect_camera is not None:
                effect_camera.close()
        finally:
            env.close()
