"""Metric tabletop segmentation. Only an RGB-D exposure and robot mounts enter."""
import cv2
import numpy as np


def cloud(frame,arms):
    z,K,T = (frame[k] for k in ("depth","K","T_world_cam"))
    v,u=np.indices(z.shape,dtype=np.float32)
    p=np.stack(((u+.5-K[0,2])*z/K[0,0],(v+.5-K[1,2])*z/K[1,1],z),-1)
    xyz=p@T[:3,:3].T+T[:3,3]
    x,y,h=xyz.transpose(2,0,1)
    center=np.mean([a["base_pos_w"] for a in arms],axis=0)
    region=((z>0)&(abs(x-center[0])<.39)&(y>center[1]+.15)&(y<center[1]+.68)&(abs(h-center[2])<.3))
    vals=h[region]
    if len(vals)<200:
        raise ValueError("insufficient depth coverage")
    hist,edges=np.histogram(vals,bins=300,range=(center[2]-.3,center[2]+.3))
    level=edges[hist.argmax()]+.001
    table=np.median(vals[abs(vals-level)<.0025])
    return xyz,region,float(table)


def segments(mask,dh,layer):
    kernel=np.ones((3,3),np.uint8)
    merged=cv2.morphologyEx(mask.astype("uint8"),cv2.MORPH_CLOSE,kernel)
    labels=cv2.connectedComponents(merged)[1]
    for i,n in enumerate(np.bincount(labels.ravel())):
        if i==0 or n<45:
            continue
        use=(labels==i)&mask
        if use.sum()<40:
            continue
        at_edge=use[:,[0,-1]].any()
        if at_edge and np.percentile(dh[use],95)>.17:
            # A robot silhouette can touch a low item in image space. Remove
            # the tall connected region only, then split again at the depth step.
            low=use&(dh<.145)
            ids=cv2.connectedComponents(low.astype("uint8"))[1]
            for j,area in enumerate(np.bincount(ids.ravel())):
                if j and area>80 and not (ids[:,[0,-1]]==j).any():
                    yield ids==j,"depth_split"
        else:
            yield use,layer


def describe(q,colors,table,layer,clipped):
    top=np.percentile(q[:,2],98.5)
    h=float(top-table)
    xy=q[:,:2]
    axis=np.linalg.eigh(np.cov(xy.T))[1][:,-1]
    yaw=np.arctan2(axis[1],axis[0])%np.pi
    rot=np.stack((axis,[-axis[1],axis[0]]),axis=1)
    lo,hi=np.percentile(xy@rot,[1,99],axis=0)
    mid=((hi+lo)*.5)@rot.T
    dims=hi-lo
    if max(dims)>.38 or min(dims)<.006 or h<.00015:
        return
    cap=xy[q[:,2]>top-min(.005,h*.30)]
    apex=np.median(cap,axis=0)
    color=np.median(colors,axis=0).astype(int)
    rect=cv2.minAreaRect((cap*1000).astype(np.float32))
    w,l=np.array(rect[1])*.001
    fill=len(cap)/len(q)
    shape="solid"
    # Square tops have nearly equal PCA eigenvalues, so align to actual faces.
    if fill>.28 and min(w,l)>.022 and max(w,l)<.091 and abs(w-l)<.012 and h>.025:
        hull=cv2.convexHull((cap*1000).astype(np.float32))
        rectangularity=cv2.contourArea(hull)/(w*l*1e6)
        if rectangularity>.91:
            mid=np.array(rect[0])*.001
            yaw=np.deg2rad(rect[2])%np.pi
            dims=np.array(sorted((w,l),reverse=True))
            shape="square top"
    # A visible rim provides a less biased center than the silhouette of
    # a hollow or image-clipped vessel. Require angular coverage and low residual.
    radial=np.linalg.norm(cap-apex,axis=1)
    rim=False
    if h>.024 and len(cap)>28 and max(dims)>.058:
        center,radius=cv2.minEnclosingCircle((cap*1000).astype(np.float32))
        center=np.array(center)*.001
        radius*=.001
        radial=np.linalg.norm(cap-center,axis=1)
        if clipped and len(cap)>=40:
            # Least squares circle for partial arc observations.
            m=np.column_stack([2*cap,np.ones(len(cap))])
            fit=np.linalg.lstsq(m,np.sum(cap*cap,axis=1),rcond=None)[0]
            radius=np.sqrt(max(0,fit[2]+fit[:2]@fit[:2]))
            center=fit[:2]
            radial=np.linalg.norm(cap-center,axis=1)
        angles=np.arctan2(cap[:,1]-center[1],cap[:,0]-center[0])
        sectors=np.count_nonzero(np.histogram(angles,12,(-np.pi,np.pi))[0])
        if (.029<radius<.110 and sectors>=6 and np.percentile(radial,20)>.70*radius
                and np.percentile(radial,93)<1.12*radius and np.linalg.norm(center-mid)<.06):
            rim=True
            shape="open round rim"
            mid=center
            dims=np.full(2,2*np.median(radial))
    if h<.004:
        shape="flat mat"
    elif h<.012 and min(dims)>.06:
        shape="thin support"
    elif h<.021 and max(dims)>.095:
        shape="slim slab"
    elif min(dims)<.024 and h>max(dims):
        shape="upright thin panel"
    elif not rim and min(dims)>.084 and h<.08:
        shape="broad platform"
    elif min(dims)>.095 and h>.13 and fill<.22:
        shape="large container with high bridge"
    low_end=0
    if dims[0]>2.25*dims[1] and h>.055 and shape=="solid":
        along=(xy-mid)@np.array([np.cos(yaw),np.sin(yaw)])
        left=q[along < -dims[0]*.24,2]
        right=q[along > dims[0]*.24,2]
        if min(len(left),len(right))>20:
            low_end=1 if np.percentile(right,90)<np.percentile(left,90) else -1
    face_height=None
    if shape=="upright thin panel":
        # Estimate the height of the protruding edge of a vertical rocker.
        normal=np.array([-np.sin(yaw),np.cos(yaw)])
        normal*=1 if normal[1]<0 else -1
        along=(xy-mid)@np.array([np.cos(yaw),np.sin(yaw)])
        front=(xy-mid)@normal
        inner=abs(along)<dims[0]*.18
        if inner.sum()>20:
            bump=inner&(front>np.percentile(front[inner],89))
            if bump.any():
                face_height=round(float(np.median(q[bump,2])-table),5)
    return dict(xy=mid.round(5).tolist(),top_xy=apex.round(5).tolist(),face_height=face_height,
                h=round(h,5),size=dims.round(5).tolist(),yaw=round(float(yaw),5),
                rgb=color.tolist(),n=len(q),shape=shape,layer=layer,clipped=bool(clipped),
                top_fraction=round(float(fill),4),low_end=low_end)


def observe(frame,arms):
    xyz,region,table=cloud(frame,arms)
    rgb=frame["rgb"]
    dh=xyz[...,2]-table
    # Split low chromatic surfaces before closing so they cannot merge with
    # the source. Use the measured planar noise floor for submillimetre mats.
    near=region&(abs(dh)<.001)
    noise=np.median(abs(dh[near])) if near.any() else 0.
    thin=region&(dh>max(6*noise,.00018))&(dh<.0021)&(np.ptp(rgb,axis=2)>40)
    thin=cv2.morphologyEx(thin.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)).astype(bool)
    high=region&(dh>.00065)&(dh<.26)&~thin
    objects=[]
    for mask,layer in ((high,"volume"),(thin,"thin_color")):
        for use,method in segments(mask,dh,layer):
            if layer=="thin_color" and use.sum()<125:
                continue
            obj=describe(xyz[use],rgb[use],table,method,use[:,[0,-1]].any())
            if obj:
                objects.append(obj)
    objects.sort(key=lambda a:-a["n"])
    return dict(table=table,candidates=objects[:10],depth_pixels=int(region.sum()))
