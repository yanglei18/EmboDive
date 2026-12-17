"""Joint servo and streaming transport used by the RoboTwin v2 controller."""
from __future__ import annotations

import numpy as np
from ...core.planner import plan_events, post_chat
from ...planning.streaming import endpoint
from time import monotonic as clock, sleep
from scipy.spatial.transform import Rotation

from .kinematics import ArmGeometry, tcp_to_link6_pose


def stream(body, connection, record):
    factory, host, port = endpoint(connection[0])
    conn = factory(host, port, timeout=connection[2])
    body["model"] = connection[1]
    record.update(request=body, raw="", chunks=[])
    start = record["t0"] = clock()
    try:
        response = post_chat(conn, body)
        for kind, ts, value in plan_events(response, clock, syntax="source_first"):
            dt = ts - start
            if kind == "timings":
                record["timings"] = value
            elif kind == "token":
                record.setdefault("first_s", dt)
                record["chunks"].append([dt, value])
                record["raw"] += value
            elif kind == "source" and "src" not in record:
                record["source_s"] = dt
                record["src"] = int(value)
            elif kind == "done":
                record["latency_s"] = dt
    except Exception as exc:
        record["error"] = type(exc).__name__
    finally:
        conn.close()


class Limit(Exception):
    pass


class Controller:
    def __init__(self, limit, table, arms, read, apply, camera):
        self.limit,self.table,self.read,self.apply,self.camera = limit,table,read,apply,camera
        self.arms = {a["arm_key"]:a for a in arms}
        self.kin = ArmGeometry.from_urdf(arms[0]["urdf"])
        self.trace,self.events,self.model = [],[],{}
        self.goals = {k:(a["init_qpos"].copy(),1.) for k,a in self.arms.items()}
        self.start = clock()
        self.next = self.start
        self.status = "return"

    def event(self, kind, **extra):
        self.events.append(dict(t=clock()-self.start,step=len(self.trace),kind=kind,**extra))

    def select(self, src, dst=None):
        def cost(k):
            b = self.arms[k]["base_pos_w"][:2]
            a = np.linalg.norm(b-src)
            d = np.linalg.norm(b-dst) if dst is not None else a
            return max(a,d)+.4*a
        return min(self.arms,key=cost)

    def fk(self,k,q):
        a=self.arms[k]
        return a["base_pos_w"]+a["base_rot_w"]@self.kin.fk_tcp_base(q)[0]

    def ik(self,k,p,yaw):
        a = self.arms[k]
        base = a["base_pos_w"]
        r = a["base_rot_w"].T
        radial = np.arctan2(p[1]-base[1],p[0]-base[0])
        yaw = radial+((yaw-radial+np.pi/2)%np.pi-np.pi/2)
        q0 = self.goals[k][0]
        best = None
        for tilt in (0,10,20,30,42,55):
            # Radial pitch relieves reach without changing the desired pinch point.
            rot = Rotation.from_rotvec(np.deg2rad(tilt)*np.array([np.sin(radial),-np.cos(radial),0.]))
            ori = (rot*Rotation.from_euler("xyz",[np.pi,0,yaw])).as_matrix()
            wrist, R = tcp_to_link6_pose(r@(p-base),r@ori)
            ok,err,q=self.kin.solve_ik_link6_base(wrist,R,q0,max_iters=24)
            miss=float(np.linalg.norm(self.fk(k,q)-p))
            if best is None or miss<best[0]:
                best = (miss,q,tilt)
            if ok and miss<.003:
                break
        return best

    def tick(self,phase,k=None):
        if len(self.trace)>=self.limit:
            raise Limit
        sleep(max(0,self.next-clock()))
        ts=clock()
        self.next=ts+.04
        live="latency_s" not in self.model and "t0" in self.model
        if not self.apply(self.goals):
            raise RuntimeError("premature physics stop")
        record=dict(t=ts-self.start,phase=phase,arm=k,pending=live,arms={})
        for name,(q,g) in self.goals.items():
            state=self.read(name)
            if not state["gripper_width_valid"]:
                raise RuntimeError("gripper encoder unavailable")
            actual=state["qpos"]
            record["arms"][name]=dict(target=q.round(6),g=g,q=actual.round(6),
                                       tcp=self.fk(name,actual).round(6),width=state["gripper_width_m"])
        self.trace.append(record)

    def move(self,k,xy,height,yaw,g,phase,rate=.115):
        p=np.array([*xy,self.table+height])
        err,q,tilt=self.ik(k,p,yaw)
        self.event(phase,arm=k,goal=p,ik_miss=err,tilt=tilt)
        q0=self.goals[k][0]
        steps=max(2,int(np.ceil(np.max(abs(q-q0))/rate)),
                  int(np.ceil(np.linalg.norm(p-self.fk(k,q0))/.014)))
        for i in range(1,steps+1):
            target=q0+(q-q0)*i/steps
            actual=self.read(k)["qpos"]
            self.goals[k]=(actual+np.clip(target-actual,-.24,.24),g)
            self.tick(phase,k)
        for _ in range(8):
            actual=self.read(k)["qpos"]
            self.goals[k]=(actual+np.clip(q-actual,-.24,.24),g)
            self.tick(phase,k)
            if np.max(abs(q-self.read(k)["qpos"]))<.008:
                break
        self.event("reached",arm=k,phase=phase,xyz=self.fk(k,self.read(k)["qpos"]))

    def grip(self,k,g,n=12):
        q,g0=self.goals[k]
        for i in range(n):
            self.goals[k]=(q,g0+(g-g0)*min((i+1)/6,1.))
            self.tick("open" if g else "close",k)
        width=self.read(k)["gripper_width_m"]
        self.event("fingers",arm=k,g=g,width=width)
        return width

    def park(self,k):
        q=self.goals[k][0]
        home=self.arms[k]["init_qpos"]
        n=max(1,int(np.ceil(np.max(abs(q-home))/.10)))
        for i in range(1,n+1):
            self.goals[k]=(q+(home-q)*i/n,1.)
            self.tick("retract",k)

    def approach(self,k,o,rim):
        xy=np.array(o["xy"])
        yaw=o["yaw"]
        if rim:
            delta=self.arms[k]["base_pos_w"][:2]-xy
            delta=delta/np.linalg.norm(delta)
            xy=xy+delta*min(o["size"])*.43
            yaw=np.arctan2(delta[1],delta[0])+np.pi/2
        return xy,yaw
