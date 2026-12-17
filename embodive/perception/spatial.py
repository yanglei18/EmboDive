"""Spatial bowl transfer from calibrated RGB-D, instruction or frozen plan, and proprioception."""
import re
import cv2
import numpy as np
from embodive.control import Frame,servo
cv2.setNumThreads(1)


def rims(rgb,elevation,z,f,plane):
    # Test RGB circle proposals against the concave depth profile. This separates
    # bowls resting on larger supports even if no silhouette gap is visible.
    height,width=elevation.shape
    gray=cv2.GaussianBlur(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(5,5),1.6)
    circles=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1.15,53,param1=75,param2=27,
                             minRadius=26,maxRadius=53)
    if circles is None:
        return
    for u,v,r in circles[0]:
        l,t=max(0,int(u)-60),max(0,int(v)-60)
        block=elevation[t:int(v)+61,l:int(u)+61]
        yy,xx=np.indices(block.shape)
        dist=np.hypot(xx+l-u,yy+t-v)
        center=np.median(block[dist<12])
        if not plane+.002<center<plane+.26:
            continue
        mpp=(z-center-.044)/(height*f)
        # A bowl rises towards its circular rim; a plate stays nearly flat.
        band=block[(dist*mpp>.045)&(dist*mpp<.060)]
        rise=band-center
        if np.mean((rise>.025)&(rise<.054))<.23:
            continue
        rim=np.percentile(band[(rise>.025)&(rise<.054)],96)
        if rim-center<.037:
            continue
        xy=(np.array([v,u])+.5-np.array([height,width])/2)*(z-rim)/(height*f)
        yield dict(name="bowl",xy=xy,rim=rim,diameter=.111,box=[u-r,v-r,2*r,2*r],via="ring")


def detect(rgb,depth,z,f):
    height,width=depth.shape
    elevation=z-depth
    hist,bins=np.histogram(elevation,range=(.1,2.),bins=1900)
    plane=float(bins[np.argmax(hist)])
    items=[]
    mask=((elevation>plane+.003)&(elevation<plane+.305)).astype(np.uint8)
    _,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    for i,(left,top,w,h,area) in enumerate(stats[1:],1):
        if area<350:
            continue
        rows,cols=np.where(labels==i)
        lo,mid,hi=np.percentile(elevation[rows,cols],[5,50,99])
        mpp=(z-hi)/(height*f)
        u,v=centers[i]
        x=(v+.5-height/2)*mpp
        y=(u+.5-width/2)*mpp
        length=max(w,h)*mpp
        diameter=min(w,h)*mpp
        name="other"
        if .122<diameter<.16 and hi-plane<.033:
            name="plate"
        elif .095<diameter<.122 and hi-mid>.016:
            name="bowl"
        elif .072<diameter<.095 and hi-mid>.02 and hi-plane<.053:
            name="ramekin"
        elif .046<diameter<.071 and .072<length<.099 and hi-lo<.01:
            name="cookie"
        elif diameter>.19 and hi-plane>.17:
            name="cabinet"
        elif .16<diameter<.21 and hi-plane<.115:
            name="stove"
        items.append(dict(name=name,xy=np.array([x,y]),rim=hi,diameter=diameter,
                          box=[int(k) for k in (left,top,w,h)]))
    for p in rims(rgb,elevation,z,f,plane):
        if not any(q["name"]=="bowl" and np.linalg.norm(p["xy"]-q["xy"])<.06 for q in items):
            items.append(p)
    return dict(plane=plane,items=items)


def select(scene,text,plan):
    if plan is not None:
        fields=plan.strip().lower().split("|")
        if len(fields)!=4 or fields[0]!="place" or fields[2]!="on" or "plate" not in fields[3]:
            return None
        spec=fields[1]
    else:
        spec=re.split(r"\s+and\s+",text.lower(),maxsplit=1)[0]
        if "plate" not in text.lower():
            return None
    parts=scene["items"]
    bowls=[p for p in parts if p["name"]=="bowl"]
    plates=[p for p in parts if p["name"]=="plate"]
    if not bowls or len(plates)!=1 or "bowl" not in spec:
        return None
    plate=plates[0]
    if "drawer" in spec or ("layer" in spec and "in " in spec):
        raised=[p for p in bowls if p["rim"]>scene["plane"]+.12]
        if len(raised)<2:
            return None
        target=min(raised,key=lambda p:p["rim"])["xy"]
    elif "cabinet" in spec:
        top=max(bowls,key=lambda p:p["rim"])
        if top["rim"]<scene["plane"]+.19:
            return None
        target=top["xy"]
    elif "center" in spec or "centre" in spec:
        target=np.zeros(2)
    elif "between" in spec and any(p["name"]=="ramekin" for p in parts):
        target=(plate["xy"]+next(p["xy"] for p in parts if p["name"]=="ramekin"))/2
    elif ("cookie" in spec or "ramekin" in spec) and not any(k in spec for k in ("next","beside","between")):
        # Infer an occluded low support from the observed elevation of the rim.
        level=scene["plane"]+.051+(.019 if "cookie" in spec else .042)
        candidate=min(bowls,key=lambda p:abs(p["rim"]-level))
        if abs(candidate["rim"]-level)>.014:
            return None
        target=candidate["xy"]
    else:
        refs=[p for p in parts if p["name"] in ("plate","cookie","ramekin","stove","cabinet")
              and p["name"] in spec]
        if "between" in spec and not refs:
            return None
        if len(refs)!=1:
            return None
        target=refs[0]["xy"]
    pick=max if "not between" in spec else min
    obj=pick(bowls,key=lambda p:np.linalg.norm(p["xy"]-target))
    return dict(bowl=obj,plate=plate,plane=scene["plane"],source=spec)


def motion(ee,decision):
    bowl=decision["bowl"]
    plate=decision["plate"]
    table=decision["plane"]
    offset=np.array([0.,.44*bowl["diameter"]])
    a=bowl["xy"]+offset
    b=plate["xy"]+offset
    travel=max(bowl["rim"]+.09,table+.17)
    grasp=bowl["rim"]-.014
    drop=plate["rim"]+.037
    stages=[
        ("approach",a,travel,False,.049,1,38,.009),
        ("descend",a,grasp,False,.035,1,31,.003),
        ("close",a,grasp,True,.03,12,12,.004),
        ("lift",a,travel,True,.028,1,34,.008),
        ("carry",b,travel,True,.034,1,60,.006),
        ("lower",b,drop,True,.025,1,42,.004),
        ("open",b,drop,False,.025,12,12,.004),
        ("retreat",b,travel,False,.03,1,220,.004)]
    for phase,xy,h,closed,speed,minimum,maximum,eps in stages:
        xyz=np.r_[xy,h]
        for n in range(maximum):
            pose=Frame(ee[0],ee[1],{},np.zeros(3))
            ee=yield phase,servo(pose,xyz,closed,speed)
            if n+1>=minimum and np.linalg.norm(ee[0]-xyz)<eps:
                break
    while True:
        ee=yield "idle",servo(Frame(ee[0],ee[1],{},np.zeros(3)),xyz,False)
