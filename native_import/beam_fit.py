"""Fit beam origins to compact paired source emitters independently of donor glass."""
import numpy as np
from fit import Rig,require
from lens_fit import components

def targets(folder):
    result={}
    for side,sign in [('l',-1),('r',1)]:
        parts=components(folder,'head',side)
        if not parts:return {}
        cloud=np.vstack(parts).reshape(-1,3)
        if cloud[:,1].min()<1100:return {}
        if np.any(np.ptp(cloud,0)>[230,180,155]):
            # Long DRL strips can share a label with a compact projector.
            # Require one unambiguous round optic, confirmed on both sides.
            bulbs=[]
            for part in parts:
                width,length,height=np.ptp(part,(0,1))
                if (len(part)>=24 and 30<=width<=100 and .75*width<=height<=1.25*width
                        and length<.65*width):
                    bulbs.append(part)
            if len(bulbs)!=1:return {}
            cloud=bulbs[0].reshape(-1,3)
            parts=bulbs
        if np.ptp(cloud[:,0])>90:
            # Prefer a physical bulb to the empty space between a pair.
            cloud=min(parts,key=lambda t:abs(t[:,:,0].mean())).reshape(-1,3)
        goal=np.median(cloud,0)
        if goal[0]*sign<280:return {}
        result['headlight_'+side]=goal
    if max(abs(result['headlight_l']*[-1,1,1]-result['headlight_r']))>28:return {}
    return result

def auxiliary_targets(rig,detail,lamps):
    """Match independent donor flare joints to the fitted optical guides, in mm."""
    name=detail.parent.name
    out={}
    def put(key,goal):
        if key not in rig.names:return
        old=rig.position(key)
        d=goal-old
        if (abs(old[0])>100 and old[0]*goal[0]<0) or old[1]*goal[1]<=0:return
        if np.isfinite(d).all() and np.linalg.norm(d)>15:
            out[key]=old+d*min(1.,385/max(abs(d)),450/np.linalg.norm(d))
    popup=all((detail/('popup_'+side+'.glb')).exists() for side in 'lr')
    # A fixed auxiliary pair in the bumper must not shine below the raised pods.
    if popup or name=='agera':
        for key in ('headlight_m','headlight_m1','foglight_m','foglight_m1','foglight_lf','foglight_rf'):
            if key not in rig.names:continue
            old=rig.position(key)
            side='l' if old[0]<0 else 'r'
            main='headlight_'+side
            if main not in rig.names:continue
            goal=rig.position(main).copy()
            if popup:
                hinge=rig.position('headlightcase_'+side+'f')
                y,z=(goal-hinge)[1:]
                goal[1:]=hinge[1:]+[.866*y-.5*z,.5*y+.866*z]
            elif main in lamps:goal=lamps[main][0].copy()
            if key.startswith('fog'):goal[1]-=80
            if old[1]>goal[1]+60:put(key,goal)
    # Shared flare profiles can leave a donor light outside the fitted lens.
    if name in ('r8','mustang_gt','ferrari_f8','supra_mk4','cam_zl1','enzo'):
        for prefix in ('headlight_','headlight_hi_'):
            for side in 'lr':
                key=prefix+side
                if key not in lamps:continue
                cloud=lamps[key]
                goal=cloud[0].copy() if len(cloud)==33 else np.median(cloud,axis=0)
                goal[1]-=58
                put(key,goal)
    if name in ('gtr_r35','rs6_avant','ferrari_f8','mclaren_p1','r34_v','contgt','eclips'):
        for side in 'lr':
            points=lamps.get('taillight_'+side)
            if points is None:continue
            center=np.median(points,axis=0)
            goal=points[np.argmin(np.linalg.norm(points-center,axis=1))].copy()
            goal[1]+=12
            put('taillight_'+side,goal)
            put('brakelight_'+side,goal)
    # A single center brake flare should sit behind the cover, not the bumper.
    if ('brakelight_m' in rig.names and 'brakelight_l' not in rig.names
            and len(lamps.get('brakelight_m',()))==22):
        put('brakelight_m',rig.position('brakelight_m')+[0,165,0])
        for side in 'lr':
            key='taillight_'+side
            if key in rig.names:put(key,rig.position(key)+[0,60,0])
    return out

def fit_beams(files,detail,highs=None,lamps=None):
    # Popup optical centers are set in the closed hinge frame during binding.
    popup=all((detail/('popup_'+s+'.glb')).exists() for s in 'lr')
    pair={} if popup else targets(detail)
    if lamps:pair.update(auxiliary_targets(Rig(bytearray(files[0].read_bytes())),detail,lamps))
    # The high-beam projector is an independent joint on some donors.
    # Require a matched pair of outboard emitters and inboard donor anchors.
    if not popup and highs and len(highs)==2:
        l,r=highs['headlight_hi_l'],highs['headlight_hi_r']
        if l[0]<-400 and r[0]>400 and min(l[1],r[1])>1100 and max(abs(l*[-1,1,1]-r))<32:
            def inboard(path):
                rig=Rig(bytearray(path.read_bytes()))
                return all(k in rig.names and 0<rig.position(k)[0]*np.sign(pt[0])<330
                           and max(abs(pt-rig.position(k)))<440 for k,pt in highs.items())
            if all(inboard(path) for path in files):
                midpoint=(l*[-1,1,1]+r)/2
                pair.update(headlight_hi_l=midpoint*[-1,1,1],headlight_hi_r=midpoint)
    if not pair:return {}
    changes={};pending=[]
    for path in files:
        data=bytearray(path.read_bytes())
        rig=Rig(data)
        if not set(pair)<=set(rig.names):return {'review':'missing beam joints'}
        for key,want in pair.items():
            original=rig.position(key)
            delta=want-original
            # A compact, mirror-validated source projector can sit far inboard
            # of a donor foglamp. Never cross sides or exceed the rig's 450 mm limit.
            if max(abs(delta))>245:
                if (max(abs(delta))>(440 if key.startswith("headlight_hi_") else 390) or original[0]*want[0]<=0 or abs(original[1])<1050
                        or np.linalg.norm(delta)>465 or not -300<want[2]<600):
                    return {'review':'beam displacement too large'}
            if np.linalg.norm(delta)<15:continue
            rig.move(key,delta,'anchor')
            changes[key]=[original.round(1).tolist(),want.round(1).tolist()]
        reread=Rig(data)
        for key,want in pair.items():
            require(np.linalg.norm(reread.position(key)-want)<15.1,'beam round trip')
        pending.append((path,data))
    if changes:
        for path,data in pending:path.write_bytes(data)
    return changes

