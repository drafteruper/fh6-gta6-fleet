"""Static screening only. Runtime seat animations and door axes come from the donor."""
import numpy as np
from details import read
from lighting import depth

def surface(folder):
    faces=[]
    for f in folder.glob('*.glb'):
        if not f.stem.endswith(('paint','glass','metal','plastic','roof')): continue
        _,attrs,idx=read(f)
        t=(attrs['POSITION']*[1000,1000,-1000])[idx]
        faces.append(t[t[:,:,1].min(axis=1)>220])
    return np.concatenate(faces) if faces else np.empty((0,3,3))

def clearance(t,seat):
    x,y,z=seat
    hits=[]
    for dx,dy in [(0,0),(-65,0),(65,0),(0,65),(0,-65)]:
        h=depth(t,x+dx,y+dy,1)
        if np.isfinite(h): hits.append(h-z)
    return round(float(np.median(hits)),1) if len(hits)>=3 else None

def check(folder,rig,report,minimum=800):
    t=surface(folder)
    results={}
    for name,(_,old,new) in next(iter(rig.values())).items():
        if name not in ('seat_dside_f','seat_pside_f','seat_dside_r','seat_pside_r'):continue
        data={k:clearance(t,s) for k,s in [('donor_mm',old),('fitted_mm',new)]}
        flags=[k+' unmeasured' if v is None else k+' low' for k,v in data.items() if v is None or v<minimum]
        if flags:report.setdefault('issues',[]).append(name+' roof clearance: '+', '.join(flags))
        source=report.get('source_anchors',{}).get(name)
        if source is not None:
            data['source_delta_y_mm']=round(new[1]-source[1],1)
            data['donor_delta_y_mm']=round(old[1]-source[1],1)
            if abs(data['donor_delta_y_mm'])>300:flags.append('large donor fore-aft mismatch')
            if abs(data['source_delta_y_mm'])>60:flags.append('check fitted fore-aft')
            if name=='seat_dside_f' and 'steeringwheel' in next(iter(rig.values())):
                steer=next(iter(rig.values()))['steeringwheel'][2]
                reach=steer[1]-new[1]
                data['wheel_reach_mm']=round(reach,1)
                if not 235<=reach<=520:flags.append('steering reach')
            if flags:report.setdefault('issues',[]).append(name+' cabin review '+', '.join(flags))
        results[name]=dict(**data,minimum_mm=minimum,review=flags)
    if not results:report.setdefault('issues',[]).append('no seat anchors to check')
    return results

def hinge(points,source):
    # For a side-opening donor, ignore the inboard roof extension of a butterfly door.
    lo,hi=np.percentile(points[:,2],[2,98])
    belt=points[(points[:,2]>lo+.22*(hi-lo))&(points[:,2]<lo+.58*(hi-lo))]
    if len(belt)<30:return None
    edge=belt[belt[:,1]>=np.percentile(belt[:,1],96)]
    x,y,z=np.median(edge,axis=0)
    if source[0]*x<=0 or abs(x)-abs(source[0])<150 or y-source[1]<130:return None
    return [float(x-np.sign(x)*35),float(y-40),float(z)]
