"""Estimate static tire clearance at both fender lips, in millimeters."""
from pathlib import Path
import numpy as np
from details import read
from fit import targets,require

def measure(folder,report,cfg):
    pts=targets(report,cfg)
    panels=[read(f)[1]['POSITION'][:,[0,2,1]]*[1000,-1000,1000] for f in Path(folder).glob('*paint.glb')]
    if not panels:return {'status':'review: no paint','raise_axles_mm':[0,0]}
    v=np.vstack(panels)
    gaps=[];ground=[]
    for i,(x,y,z) in enumerate(pts.values()):
        radius=1000*report['donorWheels'][i]['radius']
        side=v[:,0]*np.sign(x)
        diff=v[:,1]-y
        lip=(side>abs(x)-30)&(side<abs(x)+240)&(abs(diff)<min(130,radius*.42))
        if not 230<radius<560 or lip.sum()<4:
            return {'status':'review: ambiguous arch','raise_axles_mm':[0,0]}
        gap=v[lip,2]-z-np.sqrt(np.maximum(0,radius**2-diff[lip]**2))
        gaps.append(round(float(gap.min()),1))
        ground.append(radius-z)
    floor=float(min(ground)+v[:,2].min())
    result=dict(gap_mm=gaps,paint_clearance_mm=round(floor,1),raise_axles_mm=[0,0])
    pairs=np.array(gaps).reshape(2,2)
    if np.ptp(pairs,axis=1).max()>20 or min(gaps)<0 or max(gaps)>210:
        return dict(result,status='review: arch range or asymmetry')
    limit=cfg.get('ride_limit_mm',110)
    target=cfg.get('arch_gap_mm',45)
    require(0<=limit<=120 and 30<=target<=150,'invalid ride limits')
    rise=np.minimum(np.maximum(pairs.min(1)-target,0),max(0,min(limit,floor-100)))
    rise=np.minimum(rise,rise.min()+20)
    if max(gaps)<80 or not cfg.get('auto_ride',True):rise[:]=0
    result['raise_axles_mm']=np.floor(rise).astype(int).tolist()
    result['status']='corrected' if rise.max()>=1 else 'unchanged'
    result['predicted_gap_mm']=(pairs-np.floor(rise)[:,None]).round(1).flatten().tolist()
    return result

