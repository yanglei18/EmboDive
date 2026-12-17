"""LIBERO-Plus v6. Offscreen rendering stays on its owning GL thread."""
from time import monotonic as now
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from hashlib import sha256
from types import SimpleNamespace
import sys

import cv2
import numpy as np

from embodive.control import libero
from embodive.planning.streaming import stream
from embodive.simulation.episode import Limit
from .native import create, proprio
from .clock import ServoLoop
from .carry import NativeCarry, digest


def overhead(obs, table, zref, shift, distance):
    """Z-buffer two observed point clouds into the policy's original image convention."""
    h, w = 720, 900
    z, f = zref + distance, .5 / np.tan(np.pi/8)
    depth = np.full(h*w, np.inf, np.float32)
    rgb = np.zeros((h*w, 3), np.uint8)
    for view in ('agentview', 'wrist'):
        camera = obs['cameras'][view]
        K, T = camera['K'], camera['T_world_cam'].astype(np.float32)
        d = obs[view+'_depth'].astype(np.float32).reshape(camera['height'], camera['width'])
        v, u = np.indices(d.shape, dtype=np.float32)
        points = np.stack(((u+.5-K[0,2])*d/K[0,0], (v+.5-K[1,2])*d/K[1,1], d), axis=-1)
        x, y, height = (points.reshape(-1, 3) @ T[:3,:3].T + T[:3,3]).T
        dz = z - height
        valid = ((height >= table-.035) & (height < table+.33) & (d.ravel() > .025)
                 & (dz > .02) & np.isfinite(dz))
        ids = np.flatnonzero(valid)
        row = np.floor((x[ids]-shift[0])*h*f/dz[ids]+h/2).astype(int)
        col = np.floor((y[ids]-shift[1])*h*f/dz[ids]+w/2).astype(int)
        inside = (row >= 0) & (col >= 0) & (row < h) & (col < w)
        flat, ids = (row*w+col)[inside], ids[inside]
        np.minimum.at(depth, flat, dz[ids])
        visible = depth[flat] == dz[ids]
        rgb[flat[visible]] = obs[view+'_rgb'].reshape(-1, 3)[ids[visible]]
    valid = np.isfinite(depth)
    if not valid.any():
        raise RuntimeError('Empty RGB-D projection')
    dist, labels = cv2.distanceTransformWithLabels(
        (~valid).reshape(h,w).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    holes = (~valid) & (dist.ravel() <= 4.)
    nearest = np.flatnonzero(valid)[labels.ravel()[holes]-1]
    rgb[holes], depth[holes] = rgb[nearest], depth[nearest]
    depth[~np.isfinite(depth)] = z - table
    return rgb.reshape(h,w,3), depth.reshape(h,w), z, f, np.asarray(shift, float)


class Plant:
    """Only the renderer sees simulator snapshots. Contacts go to the audit log only."""
    def __init__(self, env, limit):
        self.limit = limit
        self.env = env
        self.noise = env.noise
        self.original = env.sim.step
        m = env.sim.model._model
        self.arm = np.array([m.body(int(b)).name.startswith(('robot0_', 'gripper0_'))
                             for b in m.geom_bodyid])
        self.pending = False
        self.substeps, self.contacts = 0, 0
        if not self.arm.any() or not np.any(~self.arm):
            raise RuntimeError('Invalid contact monitor')
        env.sim.step = self.physics

    def physics(self):
        self.original()
        if self.pending:
            self.substeps += 1
            pair = self.env.sim.data._data.contact.geom
            self.contacts += int(np.count_nonzero(self.arm[pair[:,0]] ^ self.arm[pair[:,1]]))

    def actuate(self, cmd, pending):
        if self.env._sim_steps_total >= self.limit:
            raise RuntimeError('Horizon exceeded')
        self.pending = pending
        self.env.wrapper.env.step(cmd)
        self.env._sim_steps_total += 1
        return proprio(self.env)

    def snapshot(self):
        # Called with the same lock as actuate. Both cameras see the same instant.
        cams = dict(agentview=self.env.front, wrist=self.env.camera('wrist'))
        return copy(self.env.sim.data._data), cams

    def render(self, snapshot):
        data, cams = snapshot
        ctx = self.env.sim._render_context_offscreen
        old = ctx.data
        ctx.data = SimpleNamespace(_data=data)
        obs = dict(cameras=cams)
        try:
            for name, cam in cams.items():
                rgb, depth = self.env.render(cam, noisy=name == 'agentview')
                obs[name+'_rgb'], obs[name+'_depth'] = rgb, depth
        finally:
            ctx.data = old
        return obs


class Vision:
    """Latest-only RGB-D feed. A skill read must be newer than its last motion."""
    def __init__(self, loop, plant, text, table):
        self.loop, self.plant = loop, plant
        self.table, self.zref = table, float(loop.origin[2]-.22)
        self.special = libero.uses_bowl_transfer(text)
        self.latest = self.first = self.candidate = None
        self.demand = False
        self.frames, self.views = [], []

    def focus(self):
        l = self.loop
        with l.cv:
            if l.reply is not None or self.candidate is None or l.finished:
                return
            seq, visual, center = self.candidate
            target = libero.focus(visual, self.special, l.agent.preview_source)
            l.update(seq, center if target is None else target, target is not None)

    def send(self, event):
        self.loop.send(event)
        if event[0] in ('op','source'):
            self.focus()

    def _scan(self, image):
        visual, center, _ = libero.scan(image, self.special)
        return visual, center

    def observe(self, shift=(0.,0.), distance=1.25):
        l = self.loop
        with l.cv:
            l.check()
            minimum = l.last_command
            requested = now()
            def fresh():
                # Never use a pre-motion image. A slow native sensor may exceed the
                # cache TTL, so accept a direct capture made after this request
                # while the robot is holding, within the same bounded wait.
                return (self.latest and self.latest[1]>=minimum and l.last_command==minimum
                        and (now()-self.latest[2]<=.25 or self.latest[2]>=requested))
            if not fresh():
                self.demand = True
                l.cv.notify_all()
                if not l.cv.wait_for(lambda: l.finished or fresh(),timeout=6.):
                    raise TimeoutError('No fresh RGB-D observation')
            l.check()
            seq,tick,taken,obs,base = self.latest
            self.views.append(dict(frame=seq,step=tick,minimum=minimum,age=now()-taken,requested=requested-l.start,
                                   shift=shift,distance=distance))
        if tuple(shift)==(0.,0.) and distance==1.25:
            return base
        return overhead(obs, self.table, self.zref, shift, distance)


class EffectVision(Vision):
    def __init__(self, *args):
        super().__init__(*args)
        self.carry = NativeCarry(self.loop,self.plant)

    def feed(self):
        l = self.loop
        next_tick = 0
        while True:
            with l.cv:
                l.cv.wait_for(lambda: l.finished or self.carry.waiting is not None or self.demand or len(l.actions)>=next_tick)
                if l.finished:
                    return
                job = self.carry.take()
                if job is None:
                    tick, taken = len(l.actions), now()
                    snapshot = self.plant.snapshot()
                    self.demand = False
                    next_tick = tick+4
            if job is not None:
                self.carry.resolve(job,lambda data,xy,d: overhead(data,self.table,self.zref,xy,d))
                continue
            obs = self.plant.render(snapshot)
            image = overhead(obs, self.table, self.zref, (0.,0.), 1.25)
            seq = len(self.frames)+1
            frame = dict(id=seq, step=tick, sampled=taken-l.start, projected=now()-l.start,
                         size=obs['agentview_rgb'].shape, noise=self.plant.noise,
                         hashes={k:sha256(obs[k].tobytes()).hexdigest()
                                 for k in ('agentview_rgb','agentview_depth','wrist_rgb','wrist_depth')})
            if seq==1:
                self.carry.bind(image)
            with l.cv:
                if l.finished:
                    return
                self.latest = (seq,tick,taken,obs,image)
                self.frames.append(frame)
                l.cv.notify_all()
            if seq==1 or l.reply is None:
                visual, center = self._scan(image)
                with l.cv:
                    if l.finished:
                        return
                    frame['recognized'] = now()-l.start
                    if seq==1:
                        self.first = visual
                        self.views.append(dict(frame=1, step=tick, shift=[0.,0.], distance=1.25))
                    if seq==1 or now()-taken<=.25:
                        self.candidate = seq, visual, center
                        self.focus()
                    l.cv.notify_all()


def drive(loop, vision, text, future, result):
    skills = None
    try:
        future.result()
        with loop.cv:
            loop.cv.wait_for(lambda: loop.finished or vision.first is not None)
            ee = loop.confirm()
            visual = vision.first
        skills = libero.LiberoSkills(text, vision.special, visual, ee, loop.step,
                                     vision.observe, vision.carry.monitor)
        stop = loop.agent.run(skills.execute)
    except Limit:
        stop = 'limit'
    except BaseException as exc:
        loop.stop(exc)
        raise
    finally:
        loop.stop()
    ctl = skills.controller if skills else None
    result.update(stop=stop, plan=getattr(ctl, "plan", skills.plan if skills else None),
                  repair=skills.repair if skills else None)
    return getattr(ctl,'events',[])


def episode(s, suite, settings, url, state_hash, smoke):
    init = now()
    env = create(s, suite)
    reset = now()
    try:
        if sha256(np.asarray(env._init_states[0]).tobytes()).hexdigest() != state_hash:
            raise ValueError("Unexpected loaded initial state")
        sys.setswitchinterval(.00075)
        start = now()
        plant = Plant(env, s.effective_max_steps)
        loop = ServoLoop(start,proprio(env),s.effective_max_steps,plant.actuate)
        text = env.task_instruction
        vision = EffectVision(loop,plant,text,env.table_z_world)
        if smoke:
            obs = plant.render(plant.snapshot())
            frame = overhead(obs, vision.table, vision.zref, (0., 0.), 1.25)
            vision._scan(frame)
            stream(vision, text, "", model=settings.model, smoke=True)
            return dict(initial_rgbd=digest(frame), steps=0, synthetic_stream=True)
        result = {}
        loop.worker.start()
        with ThreadPoolExecutor(2) as pool:
            model = pool.submit(stream, vision, text, url, model=settings.model, timeout=settings.timeout)
            policy = pool.submit(drive,loop,vision,text,model,result)
            try:
                vision.feed()
            finally:
                loop.stop()
                loop.worker.join()
            policy.result()
            m = model.result()
        if loop.error:
            raise loop.error
        vision.carry.finish()
        monitor = vision.carry.monitor
        success = bool(env.wrapper.check_success())
        trace = loop.actions
        n = len(trace)
        if n!=env._sim_steps_total or n>s.effective_max_steps:
            raise RuntimeError('Step accounting mismatch')
        wall = loop.stopped-start
        result.update(success=success,instruction=text,steps=n,sim_s=n/20,wall_s=wall,
            clock_s=loop.stopped-loop.epoch, episode_s=now()-init,reset_s=reset-init,
            drain_s=now()-loop.stopped, initial_vision_s=vision.frames[0]['recognized'],
            motion_s=next((x['returned'] for x in trace if x['moved_m']>.001),None),
            preview_steps=sum(x['phase'].startswith('preview') for x in trace),
            hold_steps=sum(x['phase']=='observe_hold' for x in trace),
            noise=plant.noise, views=len(vision.views), frames=len(vision.frames),
            contact_pairs_before_done=plant.contacts, monitored_substeps=plant.substeps,
            model_s=m['request_s'],first_token_s=m['first_token_s'])
        result.update(physical_effects=True,corrections=sum(x['event']=='correction' for x in monitor.events),
                      initial_rgbd=digest(monitor.reference),
                      loaded_state_sha=sha256(np.asarray(env._init_states[0]).tobytes()).hexdigest())
        return result
    finally:
        env.close()
