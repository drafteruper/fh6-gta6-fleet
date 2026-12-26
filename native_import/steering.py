"""Split disconnected wheel components around the measured source spindle."""
import numpy as np
from pathlib import Path
from covers import groups
from details import read, save

def select(v,i):
    x,y,z=v.T
    rim=(abs(x)<205)&(abs(y)<115)&(abs(z)<205)&(np.hypot(x,z)>135)&(np.hypot(x,z)<201)
    top=y[rim&(z>108)]
    bottom=y[rim&(z<-108)]
    slope=np.clip((np.median(top)-np.median(bottom))/290,.12,.55) if min(len(top),len(bottom))>10 else .32
    r=np.hypot(x,z*np.sqrt(1+slope*slope))
    depth=y-z*slope
    good=(r<222)&(depth>-99)&(depth<84)
    mask=good[i].all(1)
    ids=groups(i[mask],len(v))
    boundary=np.isin(i[mask],i[~mask]).any(1)
    mask[mask]=~np.isin(ids,ids[boundary])
    points=v[np.unique(i[mask])]
    return mask,points

def bind(report,scene):
    target=report.get('source_anchors',{}).get('steeringwheel')
    mount=next((p for p in scene['pieces'] if p['name']=='steeringwheel'),None)
    if target is None or not mount or not mount.get('origin'):
        report['issues'].append('steering spindle unavailable')
        return
    target=np.array(target)
    result={}
    for part in sorted(list(report['parts']),key=lambda a:a['finish']!='plastic'):
        path=Path(part['file'])
        if part.get('on') or path.stem not in ('plastic','metal','rubber'):continue
        doc,a,i=read(path)
        v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]-target
        if not (abs(v)<[225,200,225]).all(1).any():continue
        mask,q=select(v,i)
        if path.stem=='plastic':
            if len(q)<100 or not (260<np.ptp(q[:,0])<450 and np.ptp(q[:,2])>155 and q[:,0].min()<-110 and q[:,0].max()>110):
                report['issues'].append('steering rim not isolated')
                return
        elif 'plastic' not in result:continue
        if not mask.any() or mask.all():continue
        # Vertices and the final spindle share model space, including on RHD cars.
        save(path,doc,a,i[~mask])
        part['triangles']=int((~mask).sum())
        out=path.with_name('steer_'+path.name)
        save(out,doc,a,i[mask])
        result[path.stem]=int(mask.sum())
        report['parts'].append(dict(part,on='steeringwheel',name=out.stem,file=str(out),triangles=int(mask.sum())))
    if result:report['animated_steering']=result

