"""Resolve light functions against connected emitter surfaces and exterior covers in mm."""
import numpy as np
from details import read
from covers import groups
from lighting import depth

def components(folder,label,side):
    result=[]
    for path in sorted(folder.glob('*_source_'+label+'_'+side+'.glb')):
        _,a,idx=read(path)
        xyz=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
        ids=groups(idx,len(xyz))
        for g in np.unique(ids):
            t=xyz[idx[ids==g]]
            if len(t)>=2:result.append(t)
    return result

def curve(t):
    # Ring paths have a clear central hole and nearly complete angular coverage.
    u=t.mean(1)
    c=(u.min(0)+u.max(0))/2
    x,z=(u-c)[:,[0,2]].T
    angle=np.arctan2(z,x)
    order=angle.argsort()
    gap=np.diff(np.r_[angle[order],angle[order[0]]+2*np.pi])
    radius=np.hypot(x,z)
    if len(u)>=16 and gap.max()<.65 and radius.min()>.52*radius.max():
        return u[np.r_[order,order[0]]],True
    # Sort narrow segments along their principal direction, including wraparound bends.
    _,axes=np.linalg.eigh(np.cov(u.T))
    axis=axes[:,-1]
    if axis[np.argmax(abs(axis))]<0:axis=-axis
    order=np.argsort(u@axis)
    line=np.array([a.mean(0) for a in np.array_split(u[order],min(64,max(2,len(u)//2)))])
    return line,False

def trace(parts,count):
    paths=[]
    for t in parts:
        line,ring=curve(t)
        dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        if dist[-1]>5:paths.append((line,dist,ring))
    if not paths:return None
    lengths=np.array([s[-1] for _,s,_ in paths])
    weights=lengths*count/lengths.sum()
    sizes=np.floor(weights).astype(int)
    sizes[np.argsort(sizes-weights)[:count-sizes.sum()]]+=1
    pts=[]
    for (line,s,_),num in zip(paths,sizes):
        if not num:continue
        targets=(np.arange(num)+.5)*s[-1]/num
        pts.extend(np.stack([np.interp(targets,s,a) for a in line.T],axis=1))
    return np.array(pts),int((sizes>0).sum()),sum(int(r) for _,_,r in paths)

def band(t,count,kind):
    # Slice the projected triangles along the dominant axis. Use continuous
    # intervals instead of snapping a dense strip to a handful of vertices.
    u=t.mean(1)
    axis=0 if np.ptp(u[:,0])>.7*np.ptp(u[:,2]) else 2
    other=2-axis
    sign=-1 if u[:,0].mean()<0 else 1
    along=abs(u[:,axis]) if axis==0 else u[:,axis]
    start,end,level={
        'inner_taillight':(.06,.49,.7),'inner_brakelight':(.09,.5,.39),
        'indicator':(.74,.93,.55),'reversinglight':(.12,.34,.40),
        'brakelight':(.16,.84,.30),'headlight_hi':(.20,.45,.55),
        'headlight':(.46,.68,.50),'foglight':(.45,.73,.18),
        'lower_drlight':(.04,.96,.21),'drlight':(.04,.96,.75)}.get(kind,(.05,.95,.54))
    if kind=='drlight' and np.ptp(t[:,:,1])>500 and np.ptp(t[:,:,2])>230:
        level=.48
    lo,hi=np.percentile(along,[1,99])
    pts=[]
    a=t.copy()
    a[:,:,0]*=sign
    b=np.roll(a,-1,axis=1)
    for frac in start+(end-start)*(np.arange(count)+.5)/count:
        target=lo+(hi-lo)*frac
        hit=(a[:,:,axis]<target)!=(b[:,:,axis]<target)
        mask=hit.sum(1)==2
        if not mask.any():
            pts.append(u[np.argmin(abs(along-target))])
            continue
        v=a[hit];delta=b[hit]-v
        cuts=(v+delta*((target-v[:,axis])/delta[:,axis])[:,None]).reshape(-1,2,3)
        spans=np.sort(cuts[:,:,other],axis=1)
        low,high=spans.min(),spans.max()
        goal=low+level*(high-low)
        candidates=np.clip(goal,spans[:,0],spans[:,1])
        j=np.argmin(abs(candidates-goal))
        x,y=cuts[j]
        k=(candidates[j]-x[other])/(y[other]-x[other]) if y[other]!=x[other] else .5
        pts.append((x+np.clip(k,.01,.99)*(y-x))*[sign,1,1])
    return np.array(pts)
def round_pair(covers,count):
    # Multiple skins can share one lamp centre. Ignore the rectangular turn lens.
    discs=[]
    for t in sorted(covers,key=len,reverse=True):
        lo=t.min((0,1));hi=t.max((0,1));w,d,h=hi-lo
        if not (75<w<215 and .9<w/h<1.14 and d<.65*w and len(t)>=28):continue
        center=(lo+hi)/2
        if any(abs(center[0]-a[0])<32 for a,r in discs):continue
        discs.append((center,min(w,h)*.32))
    if len(discs)==4 and count>=4:
        discs.sort(key=lambda d:abs(d[0][0]))
        if np.ptp([c[2] for c,r in discs])>32:return None
        steps=np.diff([abs(c[0]) for c,r in discs])
        if min(steps)<75 or max(steps)>150:return None
        out=[]
        for (center,radius),chunk in zip(discs,np.array_split(np.arange(count),4)):
            theta=np.arange(len(chunk))*2*np.pi/len(chunk)
            out.append(center+np.stack([np.cos(theta),np.zeros_like(theta),np.sin(theta)],1)*(radius if len(chunk)>2 else 0))
        return np.vstack(out)
    if len(discs)!=2 or count<2:return None
    (a,r),(b,s)=discs
    if abs(a[2]-b[2])>45 or abs(a[0]-b[0])<1.65*(r+s):return None
    out=[]
    for (center,radius),chunk in zip(sorted(discs,key=lambda d:abs(d[0][0])),np.array_split(np.arange(count),2)):
        theta=np.arange(len(chunk))*2*np.pi/len(chunk)
        ring=center+np.stack([np.cos(theta),np.zeros_like(theta),np.sin(theta)],1)*(radius if len(chunk)>2 else 0)
        if not all(np.isfinite(depth(np.vstack(covers),x,z,-1)) for x,y,z in ring):return None
        out.append(ring)
    return np.vstack(out)

def fit(folder,role,kind,side,count,front,cache,default,label):
    if role=='tail' and not front and kind=='taillight':
        fitted=wrapped_tail(folder,side,count)
        if fitted:return fitted
    def get(k):
        if (k,side) not in cache:cache[k,side]=components(folder,k,side)
        return cache[k,side]
    if folder.parent.name=='m4_g82' and kind in ('taillight','brakelight') and not front:
        # Follow the inner lip, then the raised outer blade. Don't bridge the trunk seam.
        result=[]
        split=round(count*.56) if kind=='taillight' else 0
        for role_name,n,knots in [('lidglass',split,[(306,374),(366,352),(411,352),(570,363)]),
                                  ('outerglass',count-split,[(613,398),(661,390),(708,392),(746,411),(774,420)])]:
            if not n:continue
            contour=np.vstack(get(role_name))
            xs,zs=zip(*knots)
            for u in np.linspace(xs[0],xs[-1],n):
                x=u if side=='r' else -u
                z=np.interp(u,xs,zs)+(6 if kind=='brakelight' else 0)
                for shift in (0,2,-2,4,-4,7,-7,10,-10):
                    y=depth(contour,x,z+shift,-1)
                    if np.isfinite(y):
                        result.append([x,y-1.5,z+shift]);break
        if len(result)!=count:raise ValueError('M4 lamp missed cover')
        return np.array(result)/1000,dict(method='split rear blade',verified=count,unique=count,paths=1+int(split>0),rings=0,reason='',review='',oblique=0,emitter=0,refitted=0,unresolved=0)
    d=1 if front else -1
    covers=get('frontglass') if front else get('outerglass')+get('surfaceglass')
    covers=[t for t in covers if t[:,:,1].mean()*d>1050 and abs(t[:,:,0].mean())>110 and np.ptp(t[:,:,0])>12]
    glass=np.vstack(covers) if covers else None
    sideglass=glass
    if not front and role in ('tail','brake') and get(role) and get('lidglass'):
        zref=np.median(np.vstack(get(role))[:,:,2])
        lids=[a for a in get('lidglass') if abs(a[:,:,2].mean()-zref)<110 and abs(a[:,:,0].mean())>115]
        if lids:glass=np.vstack(covers+lids)
    inferred=False
    if glass is None or np.ptp(glass[:,:,0])<75 or np.ptp(glass[:,:,2])<12:
        from fleet_lights import surfaces
        _,v,idx,_,_=surfaces(folder,front,-1 if side=='l' else 1)[0]
        glass=v[idx]
        inferred=True
    segments=[t for t in get(role) if abs(t[:,:,0].mean())>160 and d*t[:,:,1].mean()>1050]
    source=np.vstack(segments) if segments else None
    narrow=False
    if glass is not None and source is not None and role=='tail':
        narrow=np.ptp(source[:,:,0])<.18*np.ptp(glass[:,:,0]) and abs(source[:,:,0].mean())>np.percentile(abs(glass[:,:,0]),75)
    reason='side marker rejected' if narrow else ''
    mode=role
    paths=rings=0
    if source is not None and not narrow:
        path=trace(segments,count) if count>=4 else None
        if path is not None:
            targets,paths,rings=path
        else:targets=band(source,count,kind)
    elif glass is not None:
        if not inferred and sideglass is not None:glass=sideglass
        mode='cover'
        pieces=[t for t in covers if len(t)>30 and np.ptp(t[:,:,2])>1.15*np.ptp(t[:,:,0])]
        pair=round_pair(covers,count) if kind in ('taillight','brakelight') and not front else None
        runs=2
        if pair is None and kind in ('taillight','brakelight') and count>=4 and not front:
            f=folder/('taillight_'+side+'.glb')
            if f.exists():
                _,a,i=read(f)
                v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
                ids=groups(i,len(v))
                cells=[v[i[ids==k]] for k in np.unique(ids) if 28<=np.sum(ids==k)<=80 and v[i[ids==k],1].max()<-1400]
                if len(cells)==4:
                    pair=round_pair(cells,count)
                    runs=4
        if pair is not None:
            targets=pair
            mode='paired round covers'
            paths=rings=runs
        elif kind=='taillight' and len(pieces)>=2 and count>=len(pieces)*3 and len(pieces)==len(covers):
            strips=sorted(pieces,key=lambda t:abs(t[:,:,0].mean()))
            targets=np.vstack([band(t,len(chunk),kind) for t,chunk in zip(strips,np.array_split(np.arange(count),len(strips)))])
            paths=len(pieces)
        else:
            lower=front and kind=='drlight' and folder.parent.name=='ferrari_488p'
            targets=band(glass,count,'lower_drlight' if lower else kind)
        source=None
    else:
        return default,dict(method=label,review='no named cover or emitter',verified=0)
    verified=0
    fallback=dict(oblique=0,emitter=0,refitted=0,unresolved=0)
    result=[]
    for q in targets:
        x,y,z=q
        outer=depth(glass,x,z,d) if glass is not None else np.nan
        face=depth(source,x,z,d) if source is not None else np.nan
        if np.isfinite(outer):
            # Keep the point just in front of the emitter, capped inside the outer glass.
            gap=d*(outer-face) if np.isfinite(face) else np.nan
            inset=np.clip(gap-1.5,4,22) if np.isfinite(gap) and gap>=0 else 9.
            y=outer-d*inset
            verified+=1
        elif np.isfinite(face):
            y=face-d*4
        else:y-=d*6
        point=np.array([x,y,z])
        if not np.isfinite(outer):
            point,method=secondary(point,glass,source,d)
            fallback[method]+=1
        result.append(point)
    pts=np.array(result)
    if front and kind=='drlight' and mode=='cover' and count>=16 and not get('drl'):
        # Keep speculative donor strips behind the housing. Leave turn signals intact.
        pts[:,1]-=55
        reason='recessed unverified donor DRL'
    unique=len(np.unique(pts.round(2),axis=0))
    review=[]
    if inferred:review.append('estimated cover')
    if verified<count:review.append('missing lens ray')
    if unique<.9*count:review.append('clustered')
    if mode=='cover':review.append('inferred function')
    return pts/1000,dict(**fallback,method=mode,verified=verified,unique=unique,paths=paths,rings=rings,reason=reason,review=', '.join(review))


def nearest(q,t):
    """Closest point on triangles, including edges and corners."""
    a,b,c=t.transpose(1,0,2)
    u,v=b-a,c-a
    def dot(x,y):return (x*y).sum(1)
    uu,vv,uv=dot(u,u),dot(v,v),dot(u,v)
    det=uu*vv-uv*uv
    du,dv=dot(q-a,u),dot(q-a,v)
    s=(vv*du-uv*dv)/np.where(det>1e-10,det,1)
    r=(uu*dv-uv*du)/np.where(det>1e-10,det,1)
    valid=(s>=0)&(r>=0)&(s+r<=1)&(det>1e-10)
    choices=[a[valid]+s[valid,None]*u[valid]+r[valid,None]*v[valid]]
    for x,y in ((a,b),(b,c),(c,a)):
        z=y-x
        choices.append(x+np.clip(dot(q-x,z)/np.maximum(dot(z,z),1e-12),0,1)[:,None]*z)
    points=np.vstack(choices)
    return points[np.argmin(dot(points-q,points-q))]

def secondary(q,glass,source,d):
    # A longitudinal ray can miss a lens wrapping around the corner.
    if glass is not None:
        outer=nearest(q,glass)
        delta=outer-q
        if d*delta[1]>1 and np.linalg.norm(delta)<55 and abs(delta[2])<16:
            return q,'oblique'
    if source is not None:
        emitter=nearest(q,source)
        target=emitter-[0,d*4,0]
        distance=np.linalg.norm(q-target)
        if distance<=2:return q,'emitter'
        if distance<=35:return target,'refitted'
    return q,'unresolved'

def wrapped_tail(folder,side,count):
    # Recover the upper run when the labeled emitter only spans the return around the corner.
    cover=components(folder,'outerglass',side)
    if folder.parent.name=='mclaren_p1' and count==1 and cover:
        # Fit a single running lamp away from the brake point, between the two surfaces.
        upper=[t for t in cover if t[:,:,2].min()>0 and np.ptp(t[:,:,0])>150]
        if len(upper)==2:
            x,_,z=band(np.vstack(upper),9,'taillight')[5]
            outer=depth(np.vstack(cover),x,z,-1)
            _,a,i=read(folder/('boot_mesh-taillight_'+side+'.glb'))
            v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
            inner=depth(v[i],x,z,-1)
            if not 4 < inner-outer < 40:
                raise ValueError('P1 running lamp lacks a clear lens cavity')
            return np.array([[x,outer+1.0,z]])/1000,dict(method='single wrapped lamp',verified=1,unique=1,paths=1,rings=0,reason='donor single lamp',review='check at rest',oblique=0,emitter=0,refitted=0,unresolved=0)
    if count>=12 and cover:
        upper=[t for t in cover if np.ptp(t[:,:,0])>150 and t[:,:,2].min()>0]
        bend=[t for t in cover if np.ptp(t[:,:,2])>180 and t[:,:,2].min()<0<t[:,:,2].max()]
        if len(upper)==2 and len(bend)==1 and np.ptp(np.vstack(upper)[:,:,0])>540:
            n=round(count*.68)
            targets=np.vstack([band(np.vstack(upper),n,'taillight'),band(bend[0],count-n,'taillight')])
            glass=np.vstack(cover)
            for q in targets:
                y=depth(glass,q[0],q[2],-1)
                if not np.isfinite(y):break
                q[1]=y+2.5
            else:
                return targets/1000,dict(method='wrapped lit glass',verified=count,unique=len(np.unique(targets.round(2),axis=0)),paths=2,rings=0,reason='partial source strip',review='',oblique=0,emitter=0,refitted=0,unresolved=0)
    f=folder/('boot_mesh-taillight_'+side+'.glb')
    if not f.exists() or count<12:return None
    _,a,i=read(f)
    v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
    ids=groups(i,len(v))
    parts=[v[i[ids==k]] for k in np.unique(ids)]
    long=[t for t in parts if np.ptp(t[:,:,0])>540 and np.ptp(t[:,:,1])>265 and t[:,:,1].max()<-1650 and np.ptp(t[:,:,2])<150]
    if len(long)!=3:return None
    upper=max(long,key=lambda t:t[:,:,2].mean())
    lower=[t for t in parts if 155<np.ptp(t[:,:,0])<225 and 180<np.ptp(t[:,:,2])<250 and abs(t[:,:,2].max()-upper[:,:,2].mean())<40 and t[:,:,1].max()<-1650]
    if len(lower)!=1:return None
    n=round(count*.68)
    glass=np.vstack(long+lower)
    targets=np.vstack([band(upper,n,'taillight'),band(lower[0],count-n,'taillight')])
    for q in targets:
        y=depth(glass,q[0],q[2],-1)
        if not np.isfinite(y):return None
        q[1]=y-.8
    return targets/1000,dict(method='wrapped tail surface',verified=count,unique=len(np.unique(targets.round(2),axis=0)),paths=2,rings=0,reason='partial source strip',review='surface exposure',oblique=0,emitter=0,refitted=0,unresolved=0)
