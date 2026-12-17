"""Measure robot/external contacts while the plan is incomplete."""
import numpy as np


class PendingMonitor:
    def __init__(self, a):
        self.a=a
        sim=a.scene.env.sim
        self.base=sim.step
        self.data=sim.data._data
        m=sim.model._model
        if abs(m.opt.timestep - .002) >= 1e-9:
            raise ValueError("Expected a 2 ms physics timestep")
        self.names=[m.body(m.geom(i).bodyid[0]).name for i in range(m.ngeom)]
        self.arm=np.array([k.startswith(("robot0_","gripper0_")) for k in self.names])
        if not self.arm.any():
            raise ValueError("No robot or gripper geometry")
        self.n=0
        self.contacts={}

    def sample(self):
        self.base()
        if self.a.pending:
            self.n+=1
            g=self.data.contact.geom
            for i,j in g[self.arm[g[:,0]] ^ self.arm[g[:,1]]]:
                k="/".join(sorted([self.names[i],self.names[j]]))
                self.contacts.setdefault(k,self.n)
