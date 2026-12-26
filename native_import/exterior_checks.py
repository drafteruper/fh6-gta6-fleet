"""Static geometry checks, distances in millimetres."""
import numpy as np
from fit import require
from covers import groups
from lighting import depth, guide_normals

def roof_panels(pos,faces):
    """Find broad, nearly horizontal cabin glazing misclassified as rear lamps (mm)."""
    mask=np.zeros(len(faces),bool)
    if not len(faces) or pos[faces,2].max()<450:return mask
    ids=groups(faces,len(pos))
    top=pos[faces,2].max()
    for k in np.unique(ids):
        t=pos[faces[ids==k]]
        lo=t.min((0,1));hi=t.max((0,1))
        x,y,z=hi-lo
        if (x<240 or y<160 or z>125 or lo[2]<max(350,top-170)
            or lo[0]>40 or hi[0]<-40 or max(abs(lo[1]),abs(hi[1]))>1500):continue
        normals=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        area=np.linalg.norm(normals,axis=1).sum()
        if area>60000 and abs(normals[:,2]).sum()>.91*area:
            mask|=ids==k
    return mask

def lid_support(name):
    return name in {f'strut_{part}_mesh_{side}' for part in ('male','female') for side in ('lf','rf','lr','rr','lm','rm')}

def check_track(report,cfg):
    audit={}
    for i,axle in [(0,'front'),(2,'rear')]:
        def width(field):
            a,b=report[field][i:i+2]
            return (b['centre'][0]-a['centre'][0])*1000
        source=width('modelWheels')
        donor=width('donorWheels')
        key=axle+'_track_mm'
        delta=(source-donor)/2
        explicit=key in cfg or axle+'_outward_mm' in cfg
        if not explicit and 45<abs(delta)<=140 and 1200<source<2100 and cfg.get('auto_track',True):
            cfg[key]=round(source,2)
        final=cfg.get(key,donor)+2*cfg.get(axle+'_outward_mm',0)
        audit[axle]=dict(source_mm=round(source,1),donor_mm=round(donor,1),final_mm=round(final,1),
                         radius_difference_mm=round(1000*(report['modelWheels'][i]['radius']-report['donorWheels'][i]['radius']),1))
        if abs(final-source)>90:report['issues'].append(axle+' track differs from source by >45 mm per side')
        if abs(audit[axle]['radius_difference_mm'])>45:report['issues'].append(axle+' tire radius differs by >45 mm, inspect wheel size')
    return audit


def rear_strip(pos,faces,side):
    # Work in a positive half-space. Rasterise rear-facing depth in mm.
    sign=-1 if side=='l' else 1
    t=pos[faces]*[sign,1,1]
    ids=groups(faces,len(pos))
    x=np.arange(255,1100,5)
    z=np.arange(-50,700,5)
    y=np.full((len(z),len(x)),np.inf)
    group=np.full(y.shape,-1)
    for (a,b,c),k in zip(t,ids):
        if min(a[1],b[1],c[1])>-1300:continue
        u=b-a;v=c-a;det=u[0]*v[2]-u[2]*v[0]
        if abs(det)<1e-6:continue
        ix=np.where((x>=min(a[0],b[0],c[0]))&(x<=max(a[0],b[0],c[0])))[0]
        iz=np.where((z>=min(a[2],b[2],c[2]))&(z<=max(a[2],b[2],c[2])))[0]
        if not len(ix) or not len(iz):continue
        dx=x[ix]-a[0];dz=z[iz,None]-a[2]
        i=(dx*v[2]-dz*v[0])/det;j=(dz*u[0]-dx*u[2])/det
        hit=a[1]+i*u[1]+j*v[1]
        loc=np.ix_(iz,ix)
        valid=(i>=-1e-6)&(j>=-1e-6)&(i+j<=1.000001)&(hit<y[loc])
        y[loc]=np.where(valid,hit,y[loc])
        group[loc]=np.where(valid,k,group[loc])
    best=None
    for row in range(2,len(z)-2):
        band=y[row-2:row+3]
        cols=np.flatnonzero(np.isfinite(band).all(0))
        if len(cols)<25:continue
        breaks=(np.diff(cols)>1)|(abs(np.diff(y[row,cols]))>11)
        for run in np.split(cols,np.where(breaks)[0]+1):
            if len(run)<25 or x[run].mean()<380:continue
            score=len(run)-.02*abs(z[row]-300)
            if best is None or score>best[0]:best=score,row,run
    if best is None:return None
    _,row,run=best
    keys,counts=np.unique(group[row-2:row+3,run],return_counts=True)
    mask=np.zeros(len(faces),bool)
    for k,count in zip(keys,counts):
        if count<.08*len(run)*5:continue
        shell=t[ids==k]
        if np.ptp(shell[:,:,0])<75 or np.ptp(shell[:,:,2])<16 or np.ptp(shell[:,:,2])>350:continue
        mask|=ids==k
    if not mask.any() or mask.all():return None
    pts=[]
    for col in run[1:-1]:
        for h in (-1,1):
            pts.append([sign*x[col],y[row+h,col]-2.5,z[row+h]])
    v=np.asarray(pts)
    idx=np.array([[i,i+1,i+2] for i in range(len(v)-2)],dtype=faces.dtype)
    if np.ptp(v[idx,1],axis=1).max()>18:return None
    a,b,c=v[idx].transpose(1,0,2)
    flip=np.cross(b-a,c-a)[:,1]>0
    idx[flip]=idx[flip,::-1]
    return mask,{'POSITION':(v[:,[0,2,1]]*[.001,.001,-.001]).astype('<f4'),
                 'NORMAL':(guide_normals(v,idx)[:,[0,2,1]]*[1,1,-1]).astype('<f4')},idx

def wrap_lens(pos,faces,mask,side,model,attrs,tri):
    """Include adjacent side-facing covers missed in a rear projection."""
    sign=-1 if side=='l' else 1
    ids=groups(faces,len(pos))
    main=pos[faces[mask]].reshape(-1,3)
    end=np.max(sign*main[:,0])
    # A side panel has substantial depth, overlaps the cover and faces outwards.
    for key in np.unique(ids[~mask]):
        sel=ids==key
        shell=pos[faces[sel]].reshape(-1,3)
        span=np.ptp(shell,axis=0)
        if span[1]<140 or span[2]<90 or span[0]>span[1]*.8:continue
        if not end-30<max(shell[:,0]*sign)<end+115:continue
        if abs(shell[:,1].min()-main[:,1].max())>65:continue
        if min(main[:,2].max(),shell[:,2].max())-max(main[:,2].min(),shell[:,2].min())<75:continue
        mask[sel]=True
    if model not in ('supra_gr','wrx_sti'):return mask,attrs,tri
    t=pos[faces[mask]]
    pts=[]
    if model=='supra_gr':
        # The outer blade drops around the corner. The body is offset from x=0.
        for x in np.linspace(332,733,96):
            z=np.interp(x,[332,490,550,610,658,695,733],[555,555,557,557,552,535,501])
            u=sign*x-13.615
            for h in (z-6,z+6):
                pts.append([u,depth(t,u,h,-1)-2.5,h])
    else:
        # Follow the lens on radial rays around the rear quarter.
        center=np.array([sign*460,-1670,0])
        for angle in np.linspace(.21,1.35,90):
            direction=np.array([sign*np.sin(angle),-np.cos(angle),0])
            across=np.array([np.cos(angle),sign*np.sin(angle),0])
            transformed=(t-center)@np.stack([across,direction,[0,0,1]],axis=1)
            z=np.interp(angle,[.21,.65,.9,1.15,1.35],[204,207,228,245,251])
            for h in (z-6,z+6):
                pts.append(center+direction*(depth(transformed,0,h,1)+2.5)+[0,0,h])
    v=np.asarray(pts)
    require(np.isfinite(v).all(),'incomplete curved rear cover')
    require(np.linalg.norm(np.diff(v[::2],axis=0),axis=1).max()<24,'discontinuous curved cover')
    idx=np.array([[i,i+1,i+2] for i in range(len(v)-2)],dtype=faces.dtype)
    a,b,c=v[idx].transpose(1,0,2)
    flip=np.cross(b-a,c-a)[:,1]>0
    idx[flip]=idx[flip,::-1]
    return mask,{'POSITION':(v[:,[0,2,1]]*[.001,.001,-.001]).astype('<f4'),
                 'NORMAL':(guide_normals(v,idx)[:,[0,2,1]]*[1,1,-1]).astype('<f4')},idx

def segmented_rear(pos,faces,side):
    """Three isolated tall lens covers. Sample each independently to preserve gaps."""
    sign=-1 if side=='l' else 1
    ids=groups(faces,len(pos))
    candidates=[]
    for key in np.unique(ids):
        t=pos[faces[ids==key]]*[sign,1,1]
        a,b=t.min((0,1)),t.max((0,1))
        w,d,h=b-a
        if (a[0]>300 and b[1]<-1400 and a[2]>75 and 45<w<110 and
            90<h<220 and h>w*1.25 and 35<d<210 and len(t)>=100):
            candidates.append(((a[0]+b[0])/2,key,a,b,t))
    candidates.sort(key=lambda c:c[0])
    if len(candidates)!=3:return None
    pitch=np.diff([c[0] for c in candidates])
    if min(pitch)<60 or max(pitch)>145 or np.ptp(pitch)>15:return None
    if np.ptp([c[2][2] for c in candidates])>25:return None
    points=[];tri=[]
    for _,key,a,b,t in candidates:
        start=len(points)
        for z in np.linspace(a[2]+12,b[2]-12,26):
            x=np.arange(a[0],b[0],2.)
            ys=np.array([depth(t,u,z,-1) for u in x])
            live=np.flatnonzero(np.isfinite(ys))
            if len(live)<12:return None
            for j in (live[len(live)//4],live[-1-len(live)//4]):
                # Rear faces point toward -Y. Keep the reflective guide behind the lens.
                points.append([sign*x[j],ys[j]+1.6,z])
        tri.extend([[k,k+1,k+2] for k in range(start,len(points)-2)])
    v=np.array(points);idx=np.array(tri,dtype=faces.dtype)
    if np.ptp(v[idx,1],axis=1).max()>20:return None
    a,b,c=v[idx].transpose(1,0,2)
    flip=np.cross(b-a,c-a)[:,1]>0
    idx[flip]=idx[flip,::-1]
    return np.isin(ids,[c[1] for c in candidates]),{'POSITION':(v[:,[0,2,1]]*[.001,.001,-.001]).astype('<f4'),
        'NORMAL':(guide_normals(v,idx)[:,[0,2,1]]*[1,1,-1]).astype('<f4')},idx

def hood_intersections(report,scene):
    """Hide only paired front shock visuals crossing a painted hood, retaining joint physics."""
    from details import read
    hood=[]
    for p in report['parts']:
        if p.get('on') not in ('bonnet','bonnet_mesh') or p['finish']!='paint':continue
        _,a,i=read(p['file'])
        hood.append(a['POSITION'][i]*[1000,1000,-1000])
    if not hood:return set()
    skin=np.vstack(hood)
    hits={}
    for piece in scene['pieces']:
        key=piece['name']
        if not key.startswith('shock_') or not key.endswith(('_lf','_rf')):continue
        low,high=np.array(piece['min'])*1000,np.array(piece['max'])*1000
        x,_,y=(low+high)/2
        top=depth(skin,x,-y,1)
        if np.isfinite(top) and -y>700 and high[1]-top>22:
            hits[key]=round(float(high[1]-top),1)
    paired={k for k in hits if k[:-2]+('rf' if k.endswith('lf') else 'lf') in hits}
    if paired:report['hidden_shock_visuals']={k:hits[k] for k in sorted(paired)}
    return paired

