"""Bind a native two-camera snapshot to exactly one in-flight effect check."""
from concurrent.futures import Future
from copy import deepcopy
from hashlib import sha256
from time import monotonic as now

import numpy as np

from embodive.effects.async_monitor import EffectMonitor
from embodive.effects.vision import verify_pick


def digest(frame):
    return dict(rgb_sha=sha256(frame[0].tobytes()).hexdigest(),
                depth_sha=sha256(frame[1].tobytes()).hexdigest())


class NativeCarry:
    """The control thread owns steps, the original EGL thread owns all renders."""
    def __init__(self, loop, plant):
        self.loop, self.plant = loop, plant
        self.monitor = self.waiting = self.pending = None
        self.records = []

    def bind(self, frame):
        if self.monitor is not None:
            raise RuntimeError('Reference must be the first view')
        reference = tuple(x.copy() if isinstance(x,np.ndarray) else x for x in frame)
        for item in reference:
            if isinstance(item,np.ndarray):
                item.flags.writeable = False
        self.monitor = EffectMonitor(reference,self,lambda:len(self.loop.actions),self.loop.cap)

    def launch(self, source, reference, table):
        l, m = self.loop, self.monitor
        with l.cv:
            if l.finished or (self.pending is not None and not self.pending.done()):
                return None
            if m.source is not source or m.reference is not reference:
                raise RuntimeError('Mismatched carry request')
            tick = len(l.actions)
            wrist = l.ee[0].copy()
            gap = float(np.linalg.norm(wrist[:2]-source['xy']))
            if not np.isfinite(gap) or gap<.145:
                return None
            if not tick or not l.ready:
                raise RuntimeError('Unconfirmed carry request')
            # Freeze the raw rendering input, calibration and encoder FK under
            # exactly the same step lock. No renderer can read live object data.
            stamp = now()-l.start
            snapshot = self.plant.snapshot()
            rec = dict(attempt_id=m.attempt,captured_step=tick,wrist=wrist,separation=gap,
                       source_xy=np.array(source['xy'],copy=True),sampled=stamp)
            self.records.append(rec)
            self.pending = Future()
            self.waiting = (snapshot,rec,self.pending,deepcopy(source),table,reference)
            l.cv.notify_all()
            return tick,self.pending

    def take(self):
        job,self.waiting = self.waiting,None
        return job

    def resolve(self, job, project):
        snapshot,rec,future,source,table,reference = job
        obs = self.plant.render(snapshot)
        frame = project(obs,tuple(source['xy']),1.25)
        evidence = dict(verify_pick(reference,frame,table,source,rec['wrist']),**digest(frame))
        rec.update(evidence,completed=now()-self.loop.start,
                   raw={k:sha256(obs[k].tobytes()).hexdigest()
                        for k in ('agentview_rgb','agentview_depth','wrist_rgb','wrist_depth')},
                   agent_size=obs['agentview_rgb'].shape,noise=self.plant.noise)
        with self.loop.cv:
            stale = (self.loop.finished or self.monitor.attempt!=rec['attempt_id']
                     or self.monitor.source is None or self.pending is not future)
            rec['discarded'] = stale
            if stale:
                future.cancel()
            else:
                future.set_result(evidence)

    def finish(self):
        self.monitor.end()
        if self.waiting is not None:
            _,rec,future,*_ = self.take()
            rec['discarded'] = True
            future.cancel()
