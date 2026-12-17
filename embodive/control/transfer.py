"""Active RGB-D observation, text-preserving plan grounding and proprioceptive recovery."""
import re
import cv2
import numpy as np
from embodive.control import Frame,servo
from embodive.control import DOWN
from scipy.spatial.transform import Rotation
from embodive.perception.spatial import detect,select


def preserve(text,raw):
    # Only expand a shortened source when it is a prefix of the instruction's
    # noun phrase. Never infer a target from environment identifiers or rewards.
    fields=raw.lower().split("|")
    match=re.match(r"^(?:grab|pick(?: up)?|take|lift|move|carry) (?:the |a )?(.+?) and (?:put|place|set|move|drop|lay) ",text.lower())
    if len(fields)==4 and match and match[1].startswith(fields[1]+" "):
        before=fields[1]
        fields[1]=match[1]
        return "|".join(fields),dict(before=before,after=fields[1])
    return raw,None


def extend(rgb,depth,z,f,shift):
    scene=detect(rgb,depth,z,f)
    h,w=depth.shape
    plane=scene["plane"]
    Z=z-depth-plane
    existing=scene["items"]
    def add(name,u,v,rim,dim,via):
        xy=(np.array([v,u])+.5-np.array([h,w])/2)*(z-plane-rim)/(h*f)
        if not any(o["name"]==name and np.linalg.norm(o["xy"]-xy)<.048 for o in existing):
            existing.append(dict(name=name,xy=xy,rim=plane+rim,diameter=dim,via=via))
    # A plate may sit on a shelf or appliance. Fit its colored rim independently
    # of the table plane. Exclude flat grey metal incorrectly resembling a plate.
    red,green,blue=rgb.astype(np.int16).transpose(2,0,1)
    chroma=((red-green>26)|(green-blue>38))&(red-blue>32)&(red>105)
    filled=cv2.morphologyEx(chroma.astype(np.uint8),cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    existing[:]=[a for a in existing if a["name"]!="plate" or a["rim"]<plane+.024]
    for contour in cv2.findContours(filled,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        (u,v),radius=cv2.minEnclosingCircle(contour)
        if not 41<radius<54 or cv2.contourArea(contour)<1100:
            continue
        x,y=round(u),round(v)
        if min(x,y,w-x,h-y)<16:
            continue
        base=float(np.median(Z[y-12:y+12,x-12:x+12]))
        if .003<base<.14:
            add("plate",u,v,base+.012,.136,"rgb_rim")
    # Separate coplanar surfaces from the touching plate, drawer and bowl.
    for low,high in ((.004,.021),(.016,.022)):
        band=cv2.morphologyEx(((Z>low)&(Z<high)).astype(np.uint8),cv2.MORPH_OPEN,
                              np.ones((5,5),np.uint8))
        for contour in cv2.findContours(band,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(contour)<700:
                continue
            (u,v),(a,b),_=cv2.minAreaRect(contour)
            mpp=(z-plane-high)/(h*f)
            short,long=sorted((a*mpp,b*mpp))
            if .119<short<.16 and long<.16 and low<.01:
                add("plate",u,v,.019,short,"depth_band")
            if .047<short<.071 and .07<long<.10:
                add("cookie",u,v,.019,short,"flat_top")
    # Circle fits over rising depth slices separate stacked objects.
    for level in np.arange(.03,.29,.012):
        mask=((Z>level)&(Z<.30)).astype(np.uint8)
        for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if len(contour)<5:
                continue
            (u,v),r=cv2.minEnclosingCircle(contour)
            mpp=(z-plane-level)/(h*f)
            if not .049<r*mpp<.061 or cv2.contourArea(contour)<.68*np.pi*r*r:
                continue
            i,j=round(v),round(u)
            if min(i,j,h-i,w-j)<r:
                continue
            center=float(np.median(Z[i-6:i+7,j-6:j+7]))
            rad=int(r+2)
            yy,xx=np.ogrid[-rad:rad+1,-rad:rad+1]
            patch=Z[i-rad:i+rad+1,j-rad:j+rad+1]
            if patch.shape!=(2*rad+1,2*rad+1):
                continue
            ring=patch[(xx**2+yy**2>(.83*r)**2)&(xx**2+yy**2<r*r)]
            rim=float(np.percentile(ring,90))
            if .031<rim-center<.062:
                add("bowl",u,v,rim,2*r*mpp,"depth_circle")
    for part in existing:
        part["xy"]=part["xy"]+shift
    return scene


def fuse(scan,scene):
    if scan is None:
        return dict(plane=scene["plane"],items=list(scene["items"]))
    for part in scene["items"]:
        if not any(obj["name"]==part["name"] and np.linalg.norm(obj["xy"]-part["xy"])<.046
                   for obj in scan["items"]):
            scan["items"].append(part)
    return scan


def ground(scene,plan,last=None):
    items=scene["items"]
    bowls=[o for o in items if o["name"]=="bowl"]
    plates=[o for o in items if o["name"]=="plate"]
    if not bowls or not plates:
        return None
    spec=plan.lower().split("|")[1]
    # Rank observations of a broad, low, round support ahead of merged contours.
    plate=min(plates,key=lambda p:abs(p["diameter"]-.136))
    reduced=dict(plane=scene["plane"],items=[p for p in items if p["name"]!="plate"]+[plate])
    q=select(reduced,None,plan)
    if "between" in spec and any(p["name"]=="ramekin" for p in items):
        ref=next(p["xy"] for p in items if p["name"]=="ramekin")
        delta=ref-plate["xy"]
        def deviation(o):
            x=o["xy"]-plate["xy"]
            t=float(x@delta)/max(1e-8,delta@delta)
            return np.linalg.norm(x-delta*t)+.08*abs(t-.5)
        pick=max if "not between" in spec else min
        q=dict(bowl=pick(bowls,key=deviation),plate=plate,plane=scene["plane"],source=spec)
    if "stove" in spec:
        stove=[p for p in items if p["name"]=="stove"]
        if stove:
            bowl=min(bowls,key=lambda b:np.linalg.norm(b["xy"]-stove[0]["xy"]))
            if np.linalg.norm(bowl["xy"]-stove[0]["xy"])>.155:
                return None
            q=dict(bowl=bowl,plate=plate,plane=scene["plane"],source=spec)
    if last is not None:
        near=min(bowls,key=lambda b:np.linalg.norm(b["xy"]-last))
        if np.linalg.norm(near["xy"]-last)<.095:
            q=dict(bowl=near,plate=plate,plane=scene["plane"],source=spec)
    return q


class ProgressError(Exception):
    pass


class Transfer:
    """Only step() and observe() cross the environment boundary. No success channel."""
    def __init__(self,ee,step,observe):
        self.ee=ee
        self.step=step
        self.observe=observe
        self.events=[]
        self.path=[]
        self.count=0
        self.yaw=0.

    def event(self,kind,**data):
        self.events.append(dict(step=self.count,event=kind,**data))

    def move(self,phase,xy,z,closed,speed,eps):
        target=np.r_[xy,z]
        distances=[]
        widths=[]
        self.event(phase,xyz=target)
        while True:
            cmd=servo(Frame(self.ee[0],self.ee[1],{},np.zeros(3)),target,closed,speed)
            if self.yaw:
                rot=Rotation.from_rotvec([0.,0.,self.yaw])*DOWN*Rotation.from_quat(self.ee[1]).inv()
                cmd[3:6]=np.clip(2.5*rot.as_rotvec(),-1.,1.)
            self.ee=self.step(phase,cmd)
            self.count+=1
            distances.append(float(np.linalg.norm(self.ee[0]-target)))
            widths.append(self.ee[2])
            if phase in ("lift","carry","lower") and len(widths)>=3 and max(widths[-3:])<.0025:
                raise ProgressError("empty_or_slipped")
            if phase in ("close","open"):
                if len(widths)>=5 and np.ptp(widths[-4:])<.0004:
                    return
                if phase=="open" and widths[-1]>.075:
                    return
            elif distances[-1]<eps:
                return
            if len(distances)>=14 and min(distances[-7:])>min(distances[-14:-7])-.0008:
                if phase in ("close","open") and np.ptp(widths[-5:])<.002:
                    return
                if distances[-1]<.020 and phase not in ("close","open"):
                    return
                raise ProgressError("pose_or_jaw_stalled_"+phase)

    def scan(self,plan,last):
        scene=None
        for shift in ([0.,0.],[-.32,.08],[.21,-.22],[.04,.27]):
            frame=self.observe(shift)
            scene=fuse(scene,frame)
            q=ground(scene,plan,last)
            self.event("scan",shift=shift,items=frame["items"],match=q)
            if q and sum(p["name"]=="bowl" for p in scene["items"])>=2:
                break
        return scene,q

    def execute(self,plan):
        last=None
        taken=[]
        while True:
            scene,q=self.scan(plan,last)
            if not q:
                self.event("no_grounding_after_multiview",scene=scene)
                return "unresolved_after_views"
            bowl=q["bowl"]
            plate=q["plate"]
            table=q["plane"]
            offset=.44*bowl["diameter"]
            directions=[1,-1]
            for obj in scene["items"]:
                if obj["name"]=="cabinet" and bowl["rim"]<table+.16:
                    diff=obj["xy"]-bowl["xy"]
                    if abs(diff[0])<.18 and abs(diff[1])<.30:
                        directions=sorted(directions,key=lambda d:d*diff[1])
            candidates=[(s,dy) for dy in (0.,-.008) for s in directions]
            available=[(s,dy) for s,dy in candidates if not any(
                np.linalg.norm(bowl["xy"]-loc)<.027 and (s,dy)==(side,adj) for loc,side,adj in taken)]
            if not available or len(taken)>=6:
                self.event("repeated_failed_grasps",history=taken)
                return "no_progress"
            side,adj=available[0]
            taken.append((bowl["xy"],side,adj))
            self.path.append(q)
            self.event("target",selected=q,side=side,adjustment=adj)
            in_drawer="drawer" in q["source"] or ("layer" in q["source"] and "in " in q["source"])
            self.yaw=np.pi/2 if in_drawer and adj==0. else 0.
            delta=np.array([-np.sin(self.yaw),np.cos(self.yaw)])*(side*(offset+adj))
            a=bowl["xy"]+delta
            b=plate["xy"]+delta
            travel=max(bowl["rim"]+.09,table+.17)
            grasp=bowl["rim"]-.014
            drop=plate["rim"]+.037
            try:
                self.move("approach",a,travel,False,.049,.009)
                self.move("descend",a,grasp,False,.035,.003)
                self.move("close",a,grasp,True,.03,.004)
                self.move("lift",a,travel,True,.028,.008)
                self.move("carry",b,travel,True,.034,.010)
                self.move("lower",b,drop,True,.025,.004)
                self.move("open",b,drop,False,.025,.004)
                self.move("retreat",b,drop+.125,False,.03,.009)
                self.event("finish")
                return "natural_finish"
            except ProgressError as e:
                self.event("recover",reason=str(e),jaw=self.ee[2],eef=self.ee[0])
                last=bowl["xy"]
                pos=self.ee[0].copy()
                try:
                    self.move("open",pos[:2],pos[2],False,.03,.004)
                    self.yaw=0.
                    self.move("retract",pos[:2],max(table+.19,pos[2]+.065),False,.038,.014)
                    self.move("look",np.array([-.15,0.]),table+.255,False,.047,.018)
                except ProgressError as retry:
                    self.event("blocked_recovery",reason=str(retry))
