"""Manipulation skills conditioned only on text, RGB-D geometry and robot feedback."""
import numpy as np
from scipy.spatial.transform import Rotation
from embodive.control import Frame,servo,DOWN
from embodive.perception.vision import Scene
from embodive.perception import vision
from embodive.core.executor import Skill, execute_skills
from embodive.core.recovery import retry_grasp


def noun(s):
    s=s.lower().replace("-"," ")
    for product in vision.LABELS:
        if product in s:
            return product
    for item in ("bottle","bowl","basket","mug","plate","stove","moka pot","pan","rack",
                 "drawer","cabinet","microwave","book","cup","caddy","compartment","table"):
        if item in s:
            if item in ("plate","mug","moka pot"):
                for modifier in ("left","right","yellow","red","white"):
                    if modifier in s:
                        return modifier+" "+item
            return {"compartment":"caddy","cup":"mug"}.get(item,item)
    return s


def normalize(text,raw):
    """Preserve explicit text qualifiers omitted by the model. Save both representations."""
    text=text.lower().replace("-"," ")
    plan=[]
    for part in raw.split(";"):
        fields=part.strip().split("|")
        op=fields[0]
        if len(fields)==2 and op in ("ON_SWITCH","OFF_SWITCH","OPEN","CLOSE"):
            if op=="OPEN" and "close" in text and "open" not in text:
                continue
            item=fields[1]
            if op in ("OPEN","CLOSE"):
                level=next((v for v in ("middle","bottom","top") if v in text),"top")
                item="microwave" if "microwave" in text else level+" drawer"
            plan.append(Skill(op,item,"",""))
        elif len(fields)==4 and op in ("PLACE","PUSH"):
            src,rel,dst=noun(fields[1]),fields[2],noun(fields[3])
            if "basket" in text:
                rel,dst="IN","basket"
            if "front" in text and "stove" in text:
                op,rel,dst="PUSH","FRONT","stove"
            if "drawer" in text and ("inside" in text or " in " in text or "open" in text):
                if dst=="table":
                    continue
                rel,dst="IN","drawer"
            if "microwave" in text:
                dst,rel="microwave","IN"
                if "yellow" in text and src=="mug":
                    src="yellow mug"
            if "left moka" in text:
                src,dst,rel="left moka pot","stove","ON"
            if dst=="drawer" and rel=="ON":
                dst="cabinet"
            plan.append(Skill(op,src,rel,dst))
    if "close" in text and not any(p[0]=="CLOSE" for p in plan):
        plan.append(Skill("CLOSE","microwave" if "microwave" in text else "bottom drawer","",""))
    return plan


class Controller:
    def __init__(self,ee,step,observe):
        self.ee,self.step,self.observe=ee,step,observe
        self.events=[]
        self.t=0
        self.rot=DOWN
        self.taken=[]
        self.scene=Scene(observe)
        self._initial_view = False
        self.drawer_open=False

    def event(self,kind,**extra):
        self.events.append(dict(step=self.t,event=kind,**extra))

    def move(self,phase,xy,z,closed=False,eps=.009,speed=.045,hold=0,grip=False):
        goal=np.r_[xy,z]
        self.event(phase,goal=goal,closed=closed)
        distances=[]
        stable=0
        while True:
            cmd=servo(Frame(self.ee[0],self.ee[1],{},np.zeros(3)),goal,closed,speed)
            err=self.rot*Rotation.from_quat(self.ee[1]).inv()
            cmd[3:6]=np.clip(2.5*err.as_rotvec(),-1,1)
            self.ee=self.step(phase,cmd)
            self.t+=1
            dist=np.linalg.norm(self.ee[0]-goal)
            distances.append(dist)
            if grip and self.ee[2]<.0023 and len(distances)>3:
                self.event("grip_lost",phase=phase,jaw=self.ee[2])
                return False
            if hold:
                if len(distances)>=hold:
                    return True
            elif dist<eps:
                return True
            if len(distances)>=16 and min(distances[-8:])>=min(distances[-16:-8])-.001:
                self.event("stalled",phase=phase,residual=dist)
                return dist<max(eps,.021)

    def use_initial_view(self, visual):
        """Reuse the frame captured for preview once, then resume active perception."""
        visual.observe = self.observe
        self.scene = visual
        self._initial_view = True

    def look(self,xy=(0.,0.),distance=1.25):
        if self._initial_view:
            self._initial_view = False
            self.event("observe", **self.scene.history[0])
            return
        self.scene.scan(xy,distance)
        self.event("observe",**self.scene.history[-1])

    def reset_view(self):
        self.rot=DOWN
        self.move("reopen",self.ee[0][:2],self.ee[0][2],hold=10)
        self.move("withdraw",self.ee[0][:2],self.scene.table+.25)
        self.move("clear_view",[-.20,0],self.scene.table+.28)
        self.scene=Scene(self.observe)
        self.look()

    def locate(self,name,used=()):
        return self.scene.find(name,avoid=used)

    def grasp_place(self,source,destination,relation,offset,attempt):
        label=source["name"]
        p=source["xy"]
        q=destination["xy"]+offset
        table=self.scene.table
        h=source["height"]
        support=destination["name"]
        base=destination["height"]
        self.rot=DOWN
        extra=np.zeros(2)
        if label in vision.LABELS:
            dz=.026 if label in ("milk","orange juice") else .017 if label=="ketchup" else .004
            grasp=max(.011,.5*h+dz)
            if h>.105 and p[0]<-.092:
                grasp=max(grasp,h-.025)
            if attempt:
                grasp=max(.010,grasp-.007)
            if source["size"][1]>.074 and source["size"][0]<.067:
                self.rot=Rotation.from_rotvec([0,0,np.pi/2])*DOWN
        elif label in ("bowl","plate","mug"):
            radius=dict(bowl=.049,plate=.058,mug=.040)[label]
            sign=-1 if p[1]>.18 or (support=="cabinet" and q[1]>.10) else 1
            if attempt:
                sign*=-1
            extra[1]=sign*radius
            if support=="drawer" and not self.drawer_open:
                self.rot=Rotation.from_rotvec([0,0,np.pi/2])*DOWN
                extra[:]=[radius*(-1 if attempt else 1),0.]
            grasp=max(.010,h-(.014 if label=="bowl" else .007 if label=="plate" else .027))
        elif label=="bottle":
            grasp=h-.026
            if p[0]<-.125:
                self.rot=Rotation.from_rotvec([0,.23,0])*DOWN
        elif label=="book":
            grasp=h*.68
        elif label=="moka pot":
            grasp=h*.65
            self.rot=Rotation.from_rotvec([0,0,np.pi/2])*DOWN
        elif label=="pan":
            grasp=.04
            extra[1]=.13
            self.rot=Rotation.from_rotvec([0,0,np.pi/2])*DOWN
        else:
            grasp=h*.55
        a=p+extra
        b=q+extra
        if support=="basket":
            drop=max(.208,grasp+.133)
        elif support=="cabinet":
            drop=base+grasp+.021
        elif support=="drawer":
            drop=base+grasp+.040
        elif support in ("bowl","caddy"):
            drop=base+grasp+.011
        elif support=="rack":
            drop=.170+grasp
            b=b+[.035,-.018]
        elif support=="microwave":
            drop=.04+grasp
            b=b+[0.,-.067]
        elif relation=="RIGHT":
            drop=.046
        else:
            drop=base+grasp+.006
        travel=max(.26 if support=="basket" else .178,drop+.048,h+.048)
        if support in ("rack","cabinet","drawer","caddy"):
            travel=max(travel,.319)
        if support=="microwave":
            travel=drop+.021
        self.event("transfer",source=source,destination=destination,attempt=attempt,
                   finger_offset=extra,approach=a,release=b)
        self.move("approach",a,table+max(.18,h+.068),eps=.010)
        if not self.move("descend",a,table+grasp,eps=.003,speed=.035):
            return "blocked_descent"
        self.move("close",a,table+grasp,True,hold=11)
        if not self.move("lift",a,table+travel,True,speed=.034,grip=True):
            return "lift_failed"
        self.rot=DOWN
        if support=="microwave":
            self.move("entrance",b+[0,-.175],table+travel,True,speed=.031,grip=True)
        if not self.move("carry",b,table+travel,True,eps=.009,speed=.036,grip=True):
            return "carry_failed"
        self.move("lower",b,table+drop,True,eps=.006,speed=.027,grip=True)
        self.move("open",b,table+drop,hold=12)
        if support=="microwave":
            self.move("clear_door",b+[0,-.185],table+drop)
        else:
            self.move("retreat",b,table+travel,eps=.012,speed=.037)
        return "released"

    def transfer(self,src,rel,dst,idx,total):
        def try_pick(attempt):
            for shift in ((-.28,.04),(.225,-.07),(-.05,.255),None):
                piece=self.locate(src,self.taken)
                dest=self.destination(dst)
                if piece and dest and (piece["score"]<.8 or shift is None):
                    break
                if shift is not None:
                    self.look(shift)
            if not piece or not dest:
                self.event("unresolved",item=src,destination=dst)
                return False
            offset=np.zeros(2)
            if total>1 and dst in ("basket","stove"):
                offset[0]=.034*(2*idx-1)
            if rel=="RIGHT":
                offset[1]=.122
            status=self.grasp_place(piece,dest,rel,offset,attempt)
            if status=="released":
                self.taken.append(piece["xy"])
                return True
            self.event("recover",reason=status)
            return False

        if retry_grasp(try_pick, self.reset_view):
            return True
        self.reset_view()
        return False

    def destination(self,dst):
        if dst=="drawer":
            c=self.locate("cabinet")
            if c:
                return dict(name=dst,xy=c["xy"]+[0,-np.sign(c["xy"][1])*.172],
                            height=.164 if self.drawer_open else .035)
        return self.locate(dst)

    def interact(self,op,item,dst):
        from embodive.control.articulate import interact
        return interact(self,op,item,dst)

    def run(self,text,raw):
        self.plan=normalize(text,raw)
        self.look()
        return execute_skills(self.plan, self.transfer, self.interact)
