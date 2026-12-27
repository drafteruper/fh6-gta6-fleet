"""Bind paired retractable lamp shells using only converted mesh spans and source joint metadata."""
import zipfile
import numpy as np
from source_anchors import read as bones
from source_optics import records,spans,triangles,glb
from details import read,save
from fit import require

def pivots(archive):
    with zipfile.ZipFile(archive) as z:
        for path in z.namelist():
            if not path.lower().endswith('/headlightl_a.modelbin'):continue
            data=z.read(path)
            skeleton=dict(bones(data))
            if not all('boneHeadlight'+s in skeleton for s in 'LR'):continue
            counts=[c for _,m,c,_ in records(data,True) if m.lower().replace('_','')=='carpaint']
            if len(counts)==1:return [skeleton['boneHeadlight'+s] for s in 'LR'],counts[0]
    return None

def bind(work,report,scene,archive):
    result=pivots(archive)
    if not result:return
    anchors,count=result
    names={x['name'] for x in scene['pieces']}
    require({'headlightcase_lf','headlightcase_rf'}<=names,'missing lamp hinges')
    delta=np.array(report['fit']['to'])-report['fit']['from']
    j,b=glb(next((work/'cars').glob('*.glb')))
    hits={}
    for mesh in j['meshes']:
        for prim in mesh['primitives']:
            if j['materials'][prim['material']]['name']!='Paint':continue
            idx,raw=triangles(j,b,prim)
            cuts=spans(idx)
            for start in cuts[np.isin(cuts+count,cuts)]:
                t=raw.view('<f4').reshape(-1,3,3)[start:start+count]
                center=t.mean((0,1))
                if abs(center[0])<.35 or center[2]<1.15 or np.ptp(t[:,:,0])>.48:continue
                side='l' if center[0]>0 else 'r'
                pivot=min(anchors,key=lambda p:abs(p[0]-center[0]))
                if np.linalg.norm(center-pivot)>.35:continue
                require(side not in hits,'ambiguous popup housing')
                hits[side]=(t[:,:,[0,2,1]]*[-1,1,1]+delta)*1000,(pivot[[0,2,1]]*[-1,1,1]+delta)*1000
    require(len(hits)==2,'missing paired popup geometry')
    def keys(t):
        return np.ascontiguousarray(np.round(t.mean(1)*10),dtype='i4').reshape(-1,3).view('V12').ravel()
    for side,(t,pivot) in hits.items():
        bone='headlightcase_'+side+'f'
        report['anchors'][bone]=pivot.tolist()
        found=0
        for part in list(report['parts']):
            if part['finish']!='paint' or part['name'].startswith('popup_'):continue
            file=work/'detail'/(part['name']+'.glb')
            doc,a,i=read(file)
            v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
            take=np.isin(keys(v[i]),keys(t))
            if not take.any():continue
            require(abs(int(take.sum())-count)<=3,'partial popup shell')
            path=work/'detail'/('popup_'+side+'.glb')
            save(path,doc,a,i[take])
            report['parts'].append(dict(part,name=path.stem,file=str(path),triangles=int(take.sum()),on=bone))
            found+=int(take.sum())
            if take.all():report['parts'].remove(part)
            else:
                save(file,doc,a,i[~take])
                part['triangles']=int((~take).sum())
        require(abs(found-count)<=3,'popup assignment failed')
        print('Popup',bone,found,pivot.round(1),flush=True)

    split_optics(report,hits)


def split_optics(report,hits):
    """Classify whole islands in the closed lid frame. Material alone does not imply motion."""
    from covers import groups
    from pathlib import Path
    parts=report['parts']
    total=sum(x['triangles'] for x in parts)
    lenses={s:[] for s in hits}
    for part in list(parts):
        on=part.get('on') or ''
        if on.startswith(('headlight_l','headlight_r','headlight_hi_')):
            part.setdefault('look',on)
            part['on']='bodyshell'
        if part.get('guide') or part['name'].startswith('popup_'):continue
        if part['finish'] not in ('headlight','glass','plastic','metal'):continue
        if on and not on.startswith(('headlight','bodyshell','bonnet')):continue
        path=Path(part['file'])
        doc,a,i=read(path)
        v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
        centers=v[i].mean(1)
        if centers[:,1].max()<1200:continue
        ids=groups(i,len(v))
        keep=np.ones(len(i),bool)
        for side,(shell,pivot) in hits.items():
            low,high=shell.min((0,1)),shell.max((0,1))
            # Exclude bumper lenses in front of the lid and body panels crossing it.
            # Deep round lamps can extend well below the closed lid.
            # Limit by lid width and keep the existing fore/aft bumper exclusion.
            low[2]-=min(110,max(38,.39*(high[0]-low[0])))
            near=((centers>=low-4)&(centers<=high+4)).all(1)
            take=np.zeros(len(i),bool)
            for k in np.unique(ids[near]):
                mask=ids==k
                xyz=v[np.unique(i[mask])]
                if np.any(xyz.min(0)<low-8) or np.any(xyz.max(0)>high+8):continue
                c=xyz.mean(0)-pivot
                if c[1]<10 or c[2]>-12:continue
                if part['finish'] in ('metal','plastic') and abs(c[0])>np.ptp(shell[:,:,0])*.46:continue
                if part['finish']=='glass' and len(xyz)>30 and np.ptp(xyz[:,0])>65:
                    lenses[side].append(xyz)
                take|=mask
            if not take.any():continue
            require(keep[take].all(),'popup overlap')
            keep[take]=False
            dest=path.with_name('popup_'+side+'_'+path.name)
            save(dest,doc,a,i[take])
            parts.append(dict(part,on='headlightcase_'+side+'f',name=dest.stem,
                              file=str(dest),triangles=int(take.sum())))
            print('Popup island',side,path.stem,int(take.sum()),flush=True)
        if not keep.any():parts.remove(part)
        elif not keep.all():
            save(path,doc,a,i[keep])
            part['triangles']=int(keep.sum())
    require(total==sum(x['triangles'] for x in parts),'popup triangle loss')
    anchors=report['anchors']
    offsets=[]
    for side,clouds in lenses.items():
        require(clouds,'no popup lens '+side)
        shell,pivot=hits[side]
        lens=np.vstack(clouds)
        center=(lens.min(0)+lens.max(0))/2
        anchors['headlight_'+side]=center.tolist()
        # Give recessed lenses more travel at the same donor rotation.
        # Estimate the rearward hinge extension needed to clear the closed lid.
        angle=np.deg2rad(30)
        y,z=(center-pivot)[1:]
        rim=shell.reshape(-1,3)
        surface=np.percentile(rim[np.abs(rim[:,1]-center[1])<40,2],95)
        deficit=surface+22-pivot[2]-z*np.cos(angle)-y*np.sin(angle)
        offsets.append(np.clip(deficit/np.sin(angle),0,85))
    require(abs(offsets[0]-offsets[1])<10,'asymmetric popup lift')
    for side,(_,pivot) in hits.items():
        anchors['headlightcase_'+side+'f']=(pivot-[0,max(offsets),0]).tolist()
    print('Popup hinge extension mm',max(offsets),flush=True)
