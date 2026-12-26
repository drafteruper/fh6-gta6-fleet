"""Measure static tire/fender clearance using scene tires and painted arch geometry."""
from fit import targets
from details import read
import numpy as np

def check(scene,folder,report,cfg):
    arrays=[read(f)[1]['POSITION'][:,[0,2,1]]*[1000,-1000,1000] for f in folder.glob('*paint.glb')]
    if not arrays:return {'status':'no arch geometry'}
    v=np.vstack(arrays)
    wheels=[x for x in scene['pieces'] if x.get('wheel')]
    results={}
    for i,(key,(x,y,z)) in enumerate(targets(report,cfg).items()):
        sign=np.sign(x)
        radius=report['donorWheels'][i]['radius']*1000
        original=report['modelWheels'][i]['radius']*1000
        sizes=[]
        for part in wheels:
            lo,hi=np.array(part['min'])*1000,np.array(part['max'])*1000
            mid=(lo+hi)/2
            if sign*mid[0]>0 and -mid[2]*y>0 and abs((hi-lo)[1]/2-radius)<14:
                sizes.append((hi-lo)[0])
        near=v[(sign*v[:,0]>abs(x)-25)&(abs(v[:,1]-y)<radius+120)&(v[:,2]>z-20)]
        angles=np.degrees(np.arctan2(near[:,1]-y,near[:,2]-z))
        samples=[]
        for deg in range(-80,81,20):
            patch=near[abs(angles-deg)<=10]
            if len(patch)<4:continue
            r=np.linalg.norm(patch[:,1:]-[y,z],axis=1)
            samples.append((deg,r.min()-radius,np.max(sign*patch[:,0])))
        data=dict(diameter_mm=round(radius*2,1),diameter_delta_mm=round(2*(radius-original),1))
        results[key]=data
        issues=[]
        if abs(data['diameter_delta_mm'])>30:issues.append('diameter differs')
        if len(samples)>=6:
            gap=min(row[1] for row in samples)
            data['min_radial_gap_mm']=round(float(gap),1)
            if gap<12:issues.append('tight arch')
            lips=[s[2] for s in samples if abs(s[0])<=40]
            if sizes and len(lips)>=3:
                poke=abs(x)+max(sizes)*.5-np.median(lips)
                data.update(tire_width_mm=round(float(max(sizes)),1),overhang_mm=round(float(poke),1))
                if poke>8:issues.append('outside fender')
                if poke< -65:issues.append('deep inset or wide panel')
            else:issues.append('width unavailable')
        else:issues.append('limited arch samples')
        data['review']=issues
        if issues:report.setdefault('issues',[]).append(key+' '+', '.join(issues))
    return results

def align(scene,folder,report,cfg):
    first=check(scene,folder,report,cfg)
    changed=False
    for axle,end in [('front','f'),('rear','r')]:
        if axle+'_outward_mm' in cfg or not cfg.get('auto_track',True):continue
        pair=[first.get('wheel_'+s+end,{}).get('overhang_mm') for s in 'lr']
        if None in pair or abs(pair[0]-pair[1])>24:continue
        if min(pair)>18 or max(pair)<-60:
            delta=round(float(np.clip(-12-max(pair),-74,78)),1)
            cfg[axle+'_outward_mm']=delta
            changed=True
    return check(scene,folder,report,cfg) if changed else first
