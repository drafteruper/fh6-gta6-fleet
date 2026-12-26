"""Offline placement for paired donor outlines. Source coordinates in mm."""
import numpy as np
from covers import groups
from details import read
from fit import require

def outlines(points):
    return np.split(np.arange(len(points)),np.flatnonzero(np.diff(points[:,3])<=0)+1)

def perimeter(mesh,xyz,old):
    e,c=np.unique(np.sort(np.vstack([mesh[:,[0,1]],mesh[:,[1,2]],mesh[:,[2,0]]]),axis=1),axis=0,return_counts=True)
    adj={}
    for a,b in e[c==1]:
        adj.setdefault(a,[]).append(b)
        adj.setdefault(b,[]).append(a)
    require(len(adj)>8 and all(len(x)==2 for x in adj.values()),'open contour')
    path=[min(adj)]
    while len(path)<=len(adj):
        k=next(j for j in adj[path[-1]] if len(path)==1 or j!=path[-2])
        if k==path[0]:break
        path.append(k)
    require(len(path)==len(adj),'multiple boundaries')
    rim=xyz[path+[path[0]]]
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(rim,axis=0),axis=1))]
    samples=np.stack([np.interp(np.arange(len(old))/len(old)*arc[-1],arc,col) for col in rim.T],1)
    options=[np.roll(a,i,axis=0) for a in (samples,samples[::-1]) for i in range(len(old))]
    return min(options,key=lambda a:np.square((a-a.mean(0))-(old-old.mean(0))).sum())

def fit_pair(points,folder):
    from lighting import depth
    out=points.copy()
    report=[]
    for side,sign in [('l',-1),('r',1)]:
        _,attr,idx=read(folder/f'taillight_{side}.glb')
        xyz=attr['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
        ids=groups(idx,len(xyz))
        panels=[]
        for k in np.unique(ids):
            t=xyz[idx[ids==k]]
            if np.ptp(t[:,:,0])>170 and np.ptp(t[:,:,2])>70 and len(t)>100 and (t[:,:,0]*sign).min()>280:panels.append(idx[ids==k])
        rows=[r for r in outlines(points) if len(r)>40 and np.all(points[r,1]<-1.4) and np.all(points[r,0]*sign>.25)]
        require(len(rows)==len(panels)==2,'ambiguous rear light groups')
        for row,tri in zip(sorted(rows,key=lambda r:abs(points[r,0].mean())), sorted(panels,key=lambda t:abs(xyz[t][:,:,0].mean()))):
            old=points[row,:3]*1000
            fitted=perimeter(tri,xyz,old)
            out[row,:3]=(fitted+[0,8,0])/1000
            shift=np.median(out[row,:3]*1000-old,axis=0)
            report.append((side,len(row),*shift.round(1),round(float(np.linalg.norm(np.diff(fitted,axis=0),axis=1).max()),1)))
    return out,report

