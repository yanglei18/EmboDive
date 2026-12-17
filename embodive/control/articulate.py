"""Contact skills driven by the observed surfaces of drawers, controls and kitchenware."""
import numpy as np
from scipy.spatial.transform import Rotation
from embodive.control import DOWN


def get(c,name):
    result=c.locate(name)
    for offset in ((-.32,.12),(.21,-.19),(0,.25)):
        if result:
            break
        c.look(offset)
        result=c.locate(name)
    return result


def drawer(c,item,opening):
    cabinet=get(c,"cabinet")
    if not cabinet:
        return False
    table=c.scene.table
    center=cabinet["xy"]
    side=np.array([0.,-np.sign(center[1])])
    thickness=cabinet["size"][1]
    face=center+side*(thickness/2)
    handle=face+side*.032
    z=table+cabinet["height"]-(.037 if "top" in item else .172 if "bottom" in item else .104)
    c.event("drawer_geometry",cabinet=cabinet,handle=handle,z=z)
    if not opening:
        c.rot=DOWN
        c.move("clear",handle+side*.206,table+.285,True)
        c.move("align",handle+side*.206,z+.006,True,speed=.034)
        c.move("push_shut",handle-side*.008,z,True,speed=.023)
        c.move("back_away",handle+side*.104,z+.015,True)
        c.move("release",handle+side*.104,table+.244)
        return True
    c.rot=Rotation.from_rotvec([-side[1]*np.pi/2,0.,0.])*DOWN
    c.move("position",handle+side*.113,table+.233)
    c.move("align",handle+side*.10,z)
    c.move("engage",handle,z,eps=.004,speed=.023)
    c.move("pinch",handle,z,True,hold=12)
    c.move("pull",handle+side*.168,z,True,speed=.024)
    c.move("release",handle+side*.168,z,hold=10)
    c.move("retract",handle+side*.225,z+.074)
    c.rot=DOWN
    c.move("clear",handle+side*.16,table+.315,hold=28)
    c.drawer_open=True
    return True


def switch(c,on):
    stove=get(c,"stove")
    if not stove:
        return False
    base=stove["xy"]
    expected=base+np.array([-.151,0.])
    control=c.scene.find("switch",anchor=expected)
    if not control or np.linalg.norm(control["xy"]-expected)>.05:
        c.look((-.32,.26))
        control=c.scene.find("switch",anchor=expected)
    p=control["xy"] if control and np.linalg.norm(control["xy"]-expected)<.05 else expected
    c.event("switch_geometry",stove=base,handle=p,visible=bool(control))
    table=c.scene.table
    c.rot=Rotation.from_rotvec([0.,.48 if p[0]<-.30 else 0.,0.])*DOWN
    c.move("knob_align",p,table+.16)
    c.move("knob_engage",p,table+.041,eps=.004,speed=.024)
    c.move("pinch",p,table+.041,True,hold=11)
    c.rot=Rotation.from_rotvec([0.,0.,1.57 if on else -1.57])*c.rot
    c.move("turn",p,table+.041,True,hold=24)
    c.move("release",p,table+.041,hold=9)
    c.move("retract",p,table+.176)
    c.rot=DOWN
    return True


def push(c,item):
    src=get(c,item)
    stove=get(c,"stove")
    if not src or not stove:
        return False
    p=src["xy"]
    b=stove["xy"]+np.array([.165,0.])
    delta=(b-p)/max(np.linalg.norm(b-p),.001)
    radius=.077 if item=="plate" else .042
    h=c.scene.table
    approach=p-delta*(radius+.020)
    c.rot=DOWN
    if approach[0]>.075:
        # Use two orthogonal pushes to avoid reaching outside the near edge.
        first=np.array([0.,np.sign(delta[1])])
        stage=p-first*(radius+.015)
        c.move("side_align",stage,h+.18,True)
        c.move("side_lower",stage,h+.011,True,eps=.004)
        c.move("side_push",[p[0],b[1]-first[1]*radius],h+.011,True,speed=.018)
        c.move("clear",[p[0],b[1]-first[1]*radius],h+.18)
        return True
    c.move("approach",approach,h+.177,True)
    c.move("lower",approach,h+.012,True,eps=.004)
    c.move("push",b-delta*radius,h+.012,True,speed=.019)
    c.move("retreat",b-delta*radius,h+.18)
    return True


def microwave(c):
    m=get(c,"microwave")
    if not m:
        return False
    pivot=m["xy"]+[-.161,-.12]
    h=c.scene.table
    c.rot=DOWN
    angles=np.linspace(-1.74,-.02,9)
    for i,a in enumerate(angles):
        waypoint=pivot+.22*np.array([np.cos(a),np.sin(a)])
        if not i:
            c.move("align",waypoint,h+.297,True)
        c.move("swing",waypoint,h+.145,True,speed=.023)
    c.move("clear",waypoint,h+.286)
    return True


def interact(c,op,item,dst):
    if op in ("OPEN","CLOSE"):
        if item=="microwave":
            return microwave(c)
        return drawer(c,item,op=="OPEN")
    if op=="PUSH":
        return push(c,item)
    if op in ("ON_SWITCH","OFF_SWITCH"):
        return switch(c,op=="ON_SWITCH")
    raise ValueError(op)
