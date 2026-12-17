"""One episode, one inference stream, one real-time OSC writer. No environment access here."""
from threading import Condition, Thread
from time import monotonic as now

import numpy as np

from embodive.control.libero import preview
from embodive.core import EmboDiveAgent
from embodive.simulation.episode import Limit


class ServoLoop:
    """A single-slot synchronous skill interface over an independent control clock."""
    def __init__(self, start, ee, cap, actuate, period=.05):
        self.start, self.ee, self.cap, self.actuate = start, ee, cap, actuate
        self.period = period
        self.origin = ee[0].copy()
        self.cv = Condition()
        self.worker = Thread(target=self._clock, name='osc')
        self.epoch = self.last = self.stopped = None
        self.error = self.job = self.goal = None
        self.agent = EmboDiveAgent()
        self.grip = -1.
        self.ready = self.finished = self.targeted = False
        self.frame_id = self.last_command = 0
        self.actions, self.events = [], []

    @property
    def reply(self):
        return self.agent.reply

    def stop(self, error=None):
        with self.cv:
            if not self.finished:
                self.finished, self.stopped, self.error = True, now(), error
            self.cv.notify_all()

    def check(self):
        if self.error:
            raise self.error
        if self.finished:
            raise Limit()

    def send(self, event):
        kind, ts, value = event
        with self.cv:
            if self.finished:
                return
            if kind == 'start' and self.epoch is None:
                self.epoch = ts
            elif self.epoch is None or self.reply is not None:
                raise ValueError('Out-of-order stream')
            else:
                self.agent.receive(kind, value)
            self.events.append(dict(event=kind, at=ts-self.start, step=len(self.actions), value=value))
            self.cv.notify_all()

    def update(self, seq, goal, targeted):
        with self.cv:
            if self.finished or self.reply is not None or seq < self.frame_id:
                return False
            self.frame_id, self.goal, self.targeted = seq, np.asarray(goal).copy(), targeted
            return True

    def confirm(self):
        with self.cv:
            self.check()
            if not self.reply:
                raise ValueError('Missing SSE completion')
            self.ready = True
            self.cv.notify_all()
            return self.ee

    def step(self, phase, cmd):
        with self.cv:
            self.check()
            if not self.ready or self.job is not None:
                raise RuntimeError('Skill command outside confirmed single-writer window')
            self.job = (phase, np.array(cmd, dtype=float, copy=True))
            self.cv.wait_for(lambda: self.job is None or self.finished)
            self.check()
            return self.ee

    def _command(self):
        if self.ready and self.job is not None:
            return self.job
        if self.goal is not None and self.reply is None:
            return preview(self.ee, self.goal, self.origin[2]+.015, self.targeted)
        return 'observe_hold', np.r_[np.zeros(6), self.grip]

    def _clock(self):
        try:
            with self.cv:
                self.cv.wait_for(lambda: self.epoch is not None or self.finished)
                if self.finished:
                    return
                due = self.epoch + self.period
                while not self.finished:
                    self.cv.wait_for(lambda: self.finished, max(0., due-now()))
                    if self.finished:
                        return
                    phase, cmd = self._command()
                    if cmd.shape != (7,) or not np.isfinite(cmd).all():
                        raise ValueError('Invalid OSC command')
                    pending = self.reply is None
                    if not self.ready and (cmd[2]<0 or cmd[-1]!=-1):
                        raise ValueError('Unconfirmed motion')
                    self.grip = float(cmd[-1])
                    issued = now()
                    self.ee = self.actuate(cmd, pending)
                    self.last = now()
                    self.actions.append(dict(phase=phase, cmd=cmd, ee=self.ee, issued=issued-self.start,
                        returned=self.last-self.start, due=due-self.start, pending=pending, ready=self.ready,
                        preview_frame=self.frame_id if phase.startswith('preview') else None,
                        moved_m=float(np.linalg.norm(self.ee[0]-self.origin))))
                    if phase != 'observe_hold':
                        self.last_command = len(self.actions)
                    self.job = None
                    if len(self.actions) >= self.cap:
                        self.stop()
                    self.cv.notify_all()
                    due = max(due+self.period, issued+self.period*.96)
        except BaseException as exc:
            self.stop(exc)
