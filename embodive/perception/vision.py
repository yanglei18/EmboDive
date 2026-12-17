"""Metric RGB-D observations for tabletop manipulation. No simulator state or task identifiers."""
import cv2
import numpy as np
from embodive.perception.spatial import rims

LABELS = ()
TEMPLATES = SIZES = None


def load_calibration(path):
    """Load the template bank before planning or starting camera workers."""
    global LABELS, TEMPLATES, SIZES
    with np.load(path, allow_pickle=False) as bank:
        labels = tuple(str(x).replace("_", " ") for x in bank["names"])
        templates = bank["patches"].astype(float)
        sizes = bank["sizes"]
    LABELS, TEMPLATES, SIZES = labels, templates, sizes


def plane_height(frame):
    rgb,d,z,f,shift=frame
    hist,edges=np.histogram(z-d,bins=1800,range=(-.2,1.6))
    peak=edges[int(np.argmax(hist))]
    return float(np.median((z-d)[abs(z-d-peak)<.002]))


def blocks(binary,d,z,f,shift,plane,minimum=200):
    n,lab,stats,cent=cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    H,W=d.shape
    for i,(u,v,w,h,area) in enumerate(stats[1:],1):
        if area<minimum:
            continue
        mask=lab[v:v+h,u:u+w]==i
        y,x=np.where(mask)
        xx,yy=x+u,y+v
        depth=d[yy,xx]
        pts=np.column_stack(((yy+.5-H/2)*depth/(H*f)+shift[0],
                             (xx+.5-W/2)*depth/(H*f)+shift[1],z-plane-depth))
        lo,hi=np.percentile(pts,[1,99],axis=0)
        pos=(lo+hi)[:2]/2
        yield pos,hi-lo,hi[2],(u,v,w,h),area,mask,pts


def detect(frame,table):
    if TEMPLATES is None:
        raise RuntimeError("Call load_calibration(path) before RGB-D detection")
    rgb,d,z,f,shift=frame
    h,w=d.shape
    height=z-d-table
    parts=[]
    def add(name,xy,top,dim=None,score=0.,**extra):
        if abs(xy[0])<.55 and abs(xy[1])<.52:
            parts.append(dict(name=name,xy=np.array(xy),height=top,score=float(score),
                              size=dim,**extra))
    def components(binary,minimum=200):
        return blocks(binary,d,z,f,shift,table,minimum)
    def unproject(u,v,level):
        return (np.array([v,u])+.5-np.array([h,w])/2)*(z-table-level)/(h*f)+shift
    def circles():
        for p in rims(rgb,z-d,z,f,table):
            add("bowl",p["xy"]+shift,p["rim"]-table,score=.22)
    circles()
    for xy,sz,top,box,area,mask,pts in components((height>.004)&(height<.186)):
        u,v,wi,he=box
        patch=rgb[v:v+he,u:u+wi]
        color=patch[mask].mean(axis=0)
        R,G,B=color
        short,long=sorted(sz[:2])
        if .116<short<.205 and .126<long<.215 and .125<top<.175:
            add("basket",xy,top,sz,abs(top-.145))
        if .030<short<.109 and .03<long<.119 and top<.178 and abs(xy[0])<.395:
            resized=cv2.resize(patch,(14,14),interpolation=cv2.INTER_AREA)
            err=((TEMPLATES-resized)/65)**2
            app=err.mean(axis=(1,2,3))
            dims=np.c_[SIZES[:,:2],SIZES[:,2]]
            size=np.r_[sz[:2],top]
            # Robust scaling allows resizing under perturbation and varying support heights.
            metric=np.minimum(np.sum(((dims-size)/.016)**2,axis=1),
                    np.sum(((dims[:,[1,0,2]]-size)/.016)**2,axis=1)+.32)
            costs=app+metric*.38
            for k,c in zip(LABELS,costs):
                if k in ("alphabet soup","tomato sauce") and .060<top<.105:
                    center=resized[3:-3,3:-3].astype(float).mean((0,1))
                    c+=1.1*float((center[0]>center[1])!=(k=="alphabet soup"))
                if k in ("orange juice","milk") and short>.041 and top>.11:
                    c+=1.25*float((G>1.26*B)!=(k=="orange juice"))
                if k in ("cream cheese","butter") and top<.052:
                    c+=1.75*float((B>R)!=(k=="cream cheese"))
                if k=="salad dressing" and G>R+4 and top>.117:
                    c-=.5
                if k=="ketchup" and R>G+8 and top>.124 and short<.046:
                    c-=.45
                add(k,xy,top,sz,c,appearance=app[LABELS.index(k)])
        if .075<short<.125 and long<.137 and .038<top<.09:
            add("bowl",xy,top,sz,abs(top-.051)*5)
        if .116<short<.150 and long<.156 and top<.040 and R>145:
            add("plate",xy,top,sz,.015)
        if .020<short<.062 and long<.078 and top>.128 and R<72 and G<80:
            add("bottle",xy,top,sz)
        if .025<short<.060 and .078<long<.136 and top>.105 and max(color)<120:
            add("book",xy,top,sz)
        if .044<short<.11 and .092<long<.164 and .128<top<.18 and R>120:
            bright=pts[(pts[:,2]>.116)&(patch[mask].mean(axis=1)>165)]
            center=np.median(bright,axis=0)[:2] if len(bright)>30 else xy
            add("moka pot",center,top,sz)
        if .062<short<.132 and long<.155 and .085<top<.138:
            add("mug",xy,top,sz,0,color=color)
        if .152<short<.237 and .25<long<.40 and .04<top<.085:
            dark=pts[pts[:,2]>.038]
            add("pan",np.median(dark,axis=0)[:2] if len(dark) else xy,top,sz)
    # Extract the upper ring even when two pieces touch at their bases.
    for xy,sz,top,box,area,mask,pts in components((height>.032)&(height<.09),400):
        u,v,wi,he=box
        if .088<min(sz[:2])<.119 and max(sz[:2])<.132 and .04<top<.085:
            c=unproject(u+wi/2,v+he/2,top)
            add("bowl",c,top,sz,.04)
    for xy,sz,top,box,area,mask,pts in components((height>.004)&(height<.021),1000):
        if .116<min(sz[:2]) and max(sz[:2])<.156:
            add("plate",xy,top,sz,abs(top-.019)*10)
    red,green,blue=rgb.astype(np.int16).transpose(2,0,1)
    color=((red-green>26)|(green-blue>38))&(red-blue>32)&(red>105)
    ring=cv2.morphologyEx(color.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    for c in cv2.findContours(ring,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        (u,v),r=cv2.minEnclosingCircle(c)
        if 40<r<54 and cv2.contourArea(c)>1300 and min(v,u,h-v,w-u)>15:
            level=float(np.median(height[round(v)-9:round(v)+9,round(u)-9:round(u)+9]))
            if .003<level<.098:
                add("plate",unproject(u,v,level+.012),level+.012,score=.07)
    # Segment appliance features and support surfaces independently of their bases.
    for xy,sz,top,box,area,mask,pts in components((height>.021)&(height<.034)&(np.abs(red-blue)<30),1600):
        if .142<min(sz[:2]) and max(sz[:2])<.23:
            add("stove",xy,top,sz)
    for xy,sz,top,box,area,mask,pts in components((height>.039)&(height<.066)&(np.abs(red-blue)<22),130):
        if .012<min(sz[:2]) and max(sz[:2])<.108:
            add("switch",xy,top,sz,abs(top-.059)*100)
    for xy,sz,top,box,area,mask,pts in components((height>.218)&(height<.233),3500):
        if .11<min(sz[:2]) and max(sz[:2])<.32:
            add("cabinet",xy,top,sz)
    for xy,sz,top,box,area,mask,pts in components((height>.092)&(height<.328)&(red>100)&(red-blue>31),1500):
        if .093<min(sz[:2]) and max(sz[:2])<.36 and top>.23:
            add("rack",xy,top,sz)
    for xy,sz,top,box,area,mask,pts in components((height>.011)&(height<.193)&(red<90)&(green<74)&(blue<73),1000):
        if max(sz[:2])>.245 and top>.145:
            add("caddy",xy,top,sz)
    for xy,sz,top,box,area,mask,pts in components((height>.182)&(height<.219),1800):
        if max(sz[:2])>.24:
            add("microwave",xy,top,sz)
    return parts


class Scene:
    def __init__(self,observe):
        self.observe=observe
        self.table=None
        self.objects=[]
        self.history=[]

    def scan(self,shift=(0.,0.),distance=1.25):
        frame=self.observe(shift,distance)
        if self.table is None:
            self.table=plane_height(frame)
        detected=detect(frame,self.table)
        self.objects.extend(detected)
        self.history.append(dict(table=self.table,shift=shift,parts=[p for p in detected
            if p["name"] not in LABELS or p["score"]<2.]))

    def find(self,name,avoid=(),anchor=None):
        base=name
        if "plate" in name: base="plate"
        if "mug" in name or name=="cup": base="mug"
        if "moka" in name: base="moka pot"
        pool=[]
        for p in self.objects:
            if p["name"]!=base or any(np.linalg.norm(loc-p["xy"])<.065 for loc in avoid):
                continue
            cost=p["score"]
            if anchor is not None:
                cost+=12*np.linalg.norm(anchor-p["xy"])
            if "left" in name:
                cost+=p["xy"][1]*4
            if "right" in name:
                cost-=p["xy"][1]*4
            if base=="mug":
                R,G,B=p["color"]
                cost+=(1 if "yellow" not in name and "red" not in name else -1)*(R-B)/20
            pool.append((cost,p))
        return min(pool,key=lambda x:x[0])[1] if pool else None
