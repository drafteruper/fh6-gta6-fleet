"""Procedural light guides. Coordinates in vehicle mm. No texture dependencies."""
import numpy as np

def depth(tris,x,z,sign):
    a,b,c=tris.transpose(1,0,2)
    u=b-a;v=c-a
    det=u[:,0]*v[:,2]-u[:,2]*v[:,0]
    det=np.where(abs(det)>1e-6,det,np.nan)
    i=((x-a[:,0])*v[:,2]-(z-a[:,2])*v[:,0])/det
    j=((z-a[:,2])*u[:,0]-(x-a[:,0])*u[:,2])/det
    valid=(i>=0)&(j>=0)&(i+j<=1)
    y=(a[:,1]+i*u[:,1]+j*v[:,1])[valid]
    return sign*np.max(sign*y) if len(y) else np.nan

def mount(triangles,sign,z):
    # Use the local panel at plate height, excluding the bumper below it.
    t=triangles
    t=t[(t[:,:,0].min(1)<145)&(t[:,:,0].max(1)>-145)&(t[:,:,2].min(1)<=z)&(t[:,:,2].max(1)>=z)]
    samples=np.array([depth(t,x,z,sign) for x in (-130,-65,0,65,130)])
    if np.isfinite(samples).sum()<4 or np.nanmin(samples*sign)<1200 or np.nanmax(samples)-np.nanmin(samples)>65:return None
    return float(sign*(np.nanmax(sign*samples)+5))

def lens_grid(pos,faces,d):
    from covers import groups
    ids=groups(faces,len(pos))
    surfaces=[pos[faces[ids==k]] for k in np.unique(ids)]
    candidates=[t for t in surfaces if np.ptp(t[:,:,0])>260 and t[:,:,2].min()>210]
    if not candidates:raise ValueError('rear lens missing')
    tri=max(candidates,key=len)
    x,z=tri[:,:,[0,2]].reshape(-1,2).T
    points=[];indices=[];lookup={}
    for i in np.arange(x.min(),x.max(),4):
        for j in np.arange(z.min(),z.max(),4):
            y=depth(tri,i,j,d)
            if not np.isfinite(y):continue
            lookup[i,j]=len(points)
            points.append([i,y+d*1.5,j])
            corners=[lookup.get(k) for k in [(i-4,j-4),(i-4,j),(i,j),(i,j-4)]]
            for t in (corners[:3],corners[2:]+corners[:1]):
                if None not in t and np.ptp([points[k][1] for k in t])<12:indices.append(t)
    used,rev=np.unique(np.array(indices).ravel(),return_inverse=True)
    if len(used)<200:raise ValueError('insufficient lens coverage')
    return np.array(points)[used],rev.reshape(-1,3)

def projector_surface(pos,faces,center,radius):
    # Isolate the round optical element from overlapping trim and the cover.
    from covers import groups
    ids=groups(faces,len(pos))
    candidates=[]
    for k in np.unique(ids):
        f=faces[ids==k]
        if len(f)<12:continue
        v=pos[np.unique(f)]
        span=np.ptp(v,axis=0)
        mid=(v.max(0)+v.min(0))/2
        error=np.linalg.norm(mid[[0,2]]-center)
        if error<radius*.5 and .8*radius<min(span[0],span[2]) and max(span[0],span[2])<radius*2.6:
            candidates.append((error,f,mid[[0,2]],min(span[0],span[2])*.44))
    if not candidates:
        raise ValueError('no matching optical surface')
    _,f,c,r=min(candidates,key=lambda item:item[0])
    return pos[f],c,r

def conform(piece,tri,d):
    # Sample each edge independently. Never bridge gaps with extrapolated points.
    xz=piece.copy()
    y=np.array([[depth(tri,x,z,d) for x,z in pair] for pair in xz])
    if not np.isfinite(y).all():raise ValueError('guide leaves lens footprint')
    return np.stack((xz[:,:,0],y+d*1.5,xz[:,:,1]),axis=2).reshape(-1,3)

def guide_normals(v,i):
    a,b,c=v[i].transpose(1,0,2)
    normals=np.zeros_like(v)
    for j in range(3):np.add.at(normals,i[:,j],np.cross(b-a,c-a))
    length=np.linalg.norm(normals,axis=1)
    if np.any(length<1e-10):raise ValueError('degenerate lamp surface')
    return normals/length[:,None]

def guides(model,finish,side,pos,faces):
    # Annular running lights, projector discs and a curved rear marker.
    front=finish=='headlight'
    s=1 if side=='r' else -1
    d=1 if front else -1
    origin=-8.31 if model=='gr86' else -1.93
    pieces=[]
    if front:
        shapes=[(535,152,17,1),(655,185,14,1)] if model=='gr86' else [(641,142,29,1)]
    elif model=='gtr_r35':
        shapes=[(478,314,64,46),(685,335,81,59)]
    else:shapes=[]
    for x,z,outer,inner in shapes:
        theta=np.linspace(0,2*np.pi,49)
        pieces.append(np.stack([np.c_[x+r*np.cos(theta),z+r*np.sin(theta)] for r in (outer,inner)],axis=1))
    if not front and model=='gr86':
        grid=lens_grid(pos,faces,d)
    pts=[];idx=[];centers=[]
    if not pieces:
        v,t=grid
        pts.extend(v);idx.extend(t);centers.append(v.mean(0).tolist())
    for piece in pieces:
        piece=piece.copy()
        piece[:,:,0]=origin+s*piece[:,:,0]
        tri=pos[faces]
        if front:
            center=piece[:-1,0].mean(0)
            radius=np.linalg.norm(piece[0,0]-center)
            tri,c,r=projector_surface(pos,faces,center,radius)
            piece=c+(piece-center)*(r/radius)
        else:
            from covers import groups
            ids=groups(faces,len(pos))
            x=piece[:-1,0,0].mean()
            components=[pos[faces[ids==k]] for k in np.unique(ids)]
            tri=max((t for t in components if abs(t[:,:,0].mean()-x)<30),key=len)
        # Additional radial samples follow curved lenses between the two boundaries.
        strips=np.linspace(piece[:,0],piece[:,1],7)
        for outer,inner in zip(strips,strips[1:]):
            v=conform(np.stack([outer,inner],axis=1),tri,d)
            off=len(pts);pts.extend(v)
            for k in range(off,len(pts)-2,2):idx.extend([[k,k+1,k+2],[k+1,k+3,k+2]])
        v=np.asarray(pts[-6*len(piece)*2:])
        centers.append(v.mean(0).tolist())
    v=np.array(pts);i=np.array(idx,dtype=faces.dtype)
    v,rev=np.unique(v.round(5),axis=0,return_inverse=True)
    i=rev.reshape(-1)[i].astype(faces.dtype)
    a,b,c=v[i].transpose(1,0,2)
    flip=np.cross(b-a,c-a)[:,1]*d<0
    i[flip]=i[flip,::-1]
    attrs={'POSITION':(v[:,[0,2,1]]*[.001,.001,-.001]).astype('<f4'),'NORMAL':(guide_normals(v,i)[:,[0,2,1]]*[1,1,-1]).astype('<f4')}
    return attrs,i,centers



def recess(triangles,old_z):
    # Find a plate-sized, mostly planar inset between two projecting panel lips.
    t=triangles
    t=t[(t[:,:,0].min(1)<145)&(t[:,:,0].max(1)>-145)&(t[:,:,1].min(1)<-1100)]
    z=np.arange(-300,650,5)
    profile=np.array([[depth(t,x,h,-1) for x in (-125,0,125)] for h in z])
    choices=[]
    for i in range(26,len(z)-26):
        if abs(z[i]-old_z)>320:continue
        panel=profile[i-15:i+16]
        if not np.isfinite(panel).all() or np.ptp(panel,axis=1).max()>22:continue
        line=np.linspace(panel[0],panel[-1],len(panel))
        if abs(line-panel).max()>10 or abs(line[0]-line[-1]).max()>48:continue
        lo=profile[i-26:i-15];hi=profile[i+16:i+27]
        edge=min(np.min(panel[0]-lo.min(0)),np.min(panel[-1]-hi.min(0)))
        if edge>18:
            clearance=min(np.linalg.norm(panel[0]-lo[-1]),np.linalg.norm(panel[-1]-hi[0]))
            choices.append((edge-.02*abs(z[i]-old_z)-clearance,float(z[i]),float(panel.min()-5)))
    return max(choices)[1:] if choices else None
