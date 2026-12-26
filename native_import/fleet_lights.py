"""Geometry-driven fitting for individual marker groups in merged vehicle classes."""
from pathlib import Path
import numpy as np
from fit import require
from covers import groups
from details import read
from outline_fit import outlines,perimeter,fit_pair
from lamp_points import retarget

def surfaces(folder,front,side):
    if (folder.parent/'before_optics').is_dir():folder=folder.parent/'before_optics'
    d=1 if front else -1
    end='headlight' if front else 'taillight'
    suffix=end+('_l' if side<0 else '_r')+'.glb'
    result=[]
    for path in sorted(folder.glob('*'+suffix)):
        _,a,idx=read(path)
        xyz=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
        ids=groups(idx,len(xyz))
        for k in np.unique(ids):
            faces=idx[ids==k]
            v=xyz[np.unique(faces)]
            center=(v.min(0)+v.max(0))/2
            w,length,h=np.ptp(v,axis=0)
            x,y,z=center*[side,d,1]
            if not (280<x<980 and y>1350 and -180<z<750 and length<650 and len(faces)>=3):continue
            score=min(w,380)+.25*min(h,140)-.28*length+.16*y-.15*abs(x-665)-.22*abs(z-(160 if front else 330))
            if '-' in path.name:score-=95
            if x>865 or z< -100:score-=85
            result.append((score,xyz,faces,center,path.name))
    require(result,'no reliable '+suffix+' in '+str(folder))
    # Prefer optics over low bumper reflectors and backing panels.
    high=[item for item in result if item[3][2]>(0 if front else 70)]
    if high:result=high
    return sorted(result,key=lambda t:-t[0])

def auto(name,points,folder):
    src=points[:,:3].astype(float)*1000
    out=src.copy()
    assignments=[]
    # Isolate exterior side groups and high center strips. Keep plate lamps,
    # cabin fixtures, mirrors and low fog lamps on their own attachments.
    regions={}
    for row in outlines(points):
        x,y,z=src[row].mean(0)
        if abs(y)<1350 or z>800 or z< -180:continue
        if abs(x)<220:
            if len(row)>=3 and y<0 and z>100:
                out[row,1]+=300
                assignments.append(('center','recess',len(row)))
            continue
        if abs(x)>1050:continue
        regions.setdefault((y>0,1 if x>0 else -1),[]).append(row)
    require(len(regions)==4,'unpaired donor lamps: '+name)
    if name=='corv_c8':
        paired,_=fit_pair(points,folder)
    for (front,side),rows in sorted(regions.items()):
        d=1 if front else -1
        part=('front' if front else 'rear')+('_R' if side>0 else '_L')
        candidates=surfaces(folder,front,side)
        score,v,f,c,file=candidates[0]
        lens=v[np.unique(f)]
        primary=max(rows,key=len)
        for row in rows:
            if name=='corv_c8' and not front and len(row)>40:
                out[row]=paired[row,:3]*1000
                method='paired contour'
            elif row is primary and len(row)>=35:
                # Only preserve a dense strip where it can follow a continuous rim.
                try:
                    trace=continuous(candidates,src[row])
                    out[row]=trace-[0,d*38,0]
                    method='contour'
                except ValueError:
                    out[row]=behind(lens,src[row],d,300)
                    method='recess (complex rim)'
            else:
                # A small set of dots must not imitate a continuous light bar.
                # Keep small projector sources behind the lens; bury surplus strips.
                depth=65 if front and len(row)<=3 else 300
                out[row]=behind(lens,src[row],d,depth)
                method='projector' if depth==65 else 'recess'
            assignments.append((part,method,len(row)))
    require(np.isfinite(out).all() and np.max(abs(src-out))<1400,'excessive lamp offset: '+name)
    if name=='rs6_avant':
        # Follow the hatch-mounted plate. These are separate from the red strips.
        require(len(out)==26 and np.all(abs(src[24:26,0])<30) and np.all(src[24:26,1]<-2200),'unexpected RS6 plate lamps')
        require(np.all(abs(src[1:5,2]-648)<2) and np.all(src[13:17,0]<-600) and np.all(src[17:21,0]>600),'unexpected RS6 light order')
        out[1:5,1:]=[-1869,795]
        for side,sign,start in [('l',-1,13),('r',1,17)]:
            for offset,x in enumerate([680,710,480,745]):
                file=('boot_mesh-' if x<610 else '')+'taillight_'+side+'_guide.glb'
                _,attrs,_=read(folder/file)
                verts=attrs['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
                close=verts[np.argsort(abs(verts[:,0]-sign*x))[:2]]
                out[start+offset]=close.mean(0)+[0,23,0]
        assignments=[a for a in assignments if a[0] not in ('center','rear_L','rear_R')]
        assignments.extend([('rear','lens strips',8),('center','spoiler brake',4)])
        out[24:26,1:]=[-2432,256]
        assignments.append(('rear','plate lights',2))
    if name=='corv_c8':
        # Longitudinal recess alone leaves emitters visible above the sloping nose.
        from lighting import depth
        panels=[]
        for path in [*folder.glob('*paint.glb'),*folder.glob('headlight_?.glb')]:
            _,attrs,idx=read(path)
            panels.append((attrs['POSITION']*[1000,1000,-1000])[idx])
        skin=np.vstack(panels)
        front_ids=np.concatenate([row for (front,side),rows in regions.items() if front for row in rows])
        require(len(front_ids)==30,'unexpected C8 front lights')
        for i in front_ids:
            x,y,z=out[i]
            top=depth(skin,x,y,1)
            require(np.isfinite(top) and top>250,'no C8 hood or lens above point')
            out[i,2]=min(z,top-250)
        assignments.append(('front','hood clearance',0))
    if name!='rs6_avant':
        for sign,side in [(-1,'l'),(1,'r')]:
            guide=folder/('taillight_'+side+'_guide.glb')
            if not guide.exists() or not (folder/('taillight_'+side+'_cover.glb')).exists():continue
            _,a,_=read(guide)
            strip=(a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]).reshape(-1,2,3).mean(1)
            rows=regions[(False,sign)]
            primary=max(rows,key=len)
            ids=primary if len(primary)>=5 else sorted([i for row in rows for i in row if src[i,1]<-1600],key=lambda i:sign*src[i,0])
            require(len(ids)>0,'empty tail emitter set')
            # Never interpolate through an air gap between detached vertical guides.
            runs=np.split(strip,np.flatnonzero(np.linalg.norm(np.diff(strip,axis=0),axis=1)>45)+1)
            if len(runs)==3 and all(len(r)==26 and np.ptp(r[:,2])>60 for r in runs):
                for j,i in enumerate(ids):
                    run=runs[min(2,int((j+.5)*3/len(ids)))]
                    out[i]=run[len(run)//2]+[0,15,0]
                assignments.append(('rear','isolated vertical guides',len(ids)))
                continue
            for i,t in zip(ids,np.linspace(.08,.92,len(ids)) if len(ids)>1 else [.5]):
                j=t*(len(strip)-1);k=int(j)
                at=strip[k]+(j-k)*(strip[k+1]-strip[k])
                tangent=strip[k+1]-strip[k]
                normal=sign*np.array([-tangent[1],tangent[0],0])
                if name in ('wrx_sti','supra_gr'):
                    require(np.linalg.norm(normal)>0,'degenerate rear guide')
                    out[i]=at+normal/np.linalg.norm(normal)*(25 if len(ids)>10 else 14)
                else:out[i]=at+[0,35 if len(ids)>10 else 23,0]
            assignments.append(('rear','separate lens and strip',len(ids)))
    if name=='supra_gr':
        require(len(out)==15 and np.all(abs(src[:2,0])<55) and np.all(src[:2,1]<-2300),'unexpected plate lamp order')
        out[:2,0]-=13.6
        out[:2,1:]=[-2107,440]
        assignments.append(('rear','plate lamps',2))
    mask=np.any(out!=src,axis=1)
    points[mask,:3]=out[mask]/1000
    return assignments

def behind(lens,old,d,depth):
    # Use nearest surface samples while preserving the order of each group.
    low,high=np.percentile(lens[:,[0,2]],[15,85],axis=0)
    xz=old[:,[0,2]]
    target=(low+high)/2+(xz-xz.mean(0))*np.minimum(1,(high-low)/np.maximum(1,np.ptp(xz,axis=0)))
    result=[]
    for x,z in target:
        err=np.hypot(lens[:,0]-x,lens[:,2]-z)
        close=lens[err<=err.min()+4]
        result.append([x,close[:,1].mean()-d*depth,z])
    return np.array(result)

def continuous(candidates,old):
    for _,v,f,_,_ in candidates[:8]:
        try:trace=perimeter(f,v,old)
        except ValueError:continue
        extent=np.ptp(trace,axis=0)
        gap=np.linalg.norm(np.roll(trace,1,axis=0)-trace,axis=1)
        if max(extent[0],extent[2])>=60 and gap.max()<48 and gap.mean()>1:
            return trace
    raise ValueError('no suitable continuous rim')

