"""Inspect the source during carry, without waiting on a camera in the servo loop."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from hashlib import sha256
from time import monotonic

import numpy as np

from embodive.effects.vision import verify_pick


class CarryCamera:
    """The rendering context belongs exclusively to the worker thread."""

    def __init__(self, make_camera, capture, snapshot, zref):
        self.capture, self.snapshot, self.zref = capture, snapshot, zref
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rgbd-effect")
        self.pending = None
        # Reuse the initial camera. Creating an OSMesa renderer mid-carry
        # stalls the Python servo even if the constructor runs on a worker.
        try:
            self.camera = self.pool.submit(make_camera).result()
        except BaseException:
            self.pool.shutdown()
            raise

    def _render(self, data, shift, distance):
        self.camera.data = data
        return self.capture(self.camera, self.zref, shift, distance)

    def observe(self, data, shift, distance):
        # Only the policy waits for its requested observation. Never hold
        # the simulation condition while rendering or waiting for the worker.
        return self.pool.submit(self._render, data, shift, distance).result()

    def _capture(self, data, wrist, source, reference, table):
        frame = self._render(data, tuple(source["xy"]), 1.25)
        verdict = verify_pick(reference, frame, table, source, wrist)
        return dict(verdict, rgb_sha=sha256(frame[0].tobytes()).hexdigest(),
                    depth_sha=sha256(frame[1].tobytes()).hexdigest())

    def launch(self, source, reference, table):
        if self.pending is not None and not self.pending.done():
            return None
        tick, data, wrist = self.snapshot(copy)
        self.pending = self.pool.submit(self._capture, data, wrist, source, reference, table)
        return tick, self.pending

    def close(self):
        try:
            self.pool.submit(self.camera.close).result()
        finally:
            self.pool.shutdown()


class EffectMonitor:
    """Bind a delayed visual observation to exactly one physical attempt."""

    def __init__(self, reference, camera, clock, cap):
        self.reference, self.camera, self.clock, self.cap = reference, camera, clock, cap
        self.events = []
        self.attempt = 0
        self.job = self.source = None

    def log(self, event, **data):
        self.events.append(dict(event=event, step=self.clock(), attempt_id=self.attempt, **data))

    def remaining(self):
        return self.cap - self.clock()

    def begin(self, source, table):
        self.end()
        self.attempt += 1
        self.source, self.table = source, table
        self.tried = False
        self.state = "unknown"
        self.log("pick_start", source=source["name"], xy=source["xy"])

    def update(self, phase, ee):
        if self.source is None:
            return
        if phase == "carry" and not self.tried:
            if np.linalg.norm(ee[0][:2]-self.source["xy"]) >= .145:
                self.tried = True
                self.start = monotonic()
                self.job = self.camera.launch(self.source, self.reference, self.table)
                if self.job is None:
                    self.log("pick_check", state="unknown", reason="camera_busy")
        if self.job is not None and self.job[1].done():
            tick, future = self.job
            self.job = None
            result = future.result()
            self.state = result["state"]
            self.log("pick_check", captured_step=tick, age_steps=self.clock()-tick,
                     elapsed_s=monotonic()-self.start, **result)

    def end(self):
        if self.source is not None:
            if self.job is not None:
                self.log("pick_check", state="unknown", reason="missed_window", captured_step=self.job[0])
            elif not self.tried:
                self.log("pick_check", state="unknown", reason="insufficient_separation")
        self.source = self.job = None
