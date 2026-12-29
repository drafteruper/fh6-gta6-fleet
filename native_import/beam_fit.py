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

def raised_center(rig,side):
    hinge=rig.position('headlightcase_'+side+'f')
    center=rig.position('headlight_'+side)
    y,z=(center-hinge)[1:]
    angle=np.deg2rad(30.)
    return hinge+[center[0]-hinge[0],y*np.cos(angle)-z*np.sin(angle),y*np.sin(angle)+z*np.cos(angle)]

def pod_face(center, width, height):
    # Six concentric rows on the closed lens plane. The child joint rotates
    # the cloud about the case hinge when the lamp is deployed.
    basis=np.array([[1,0,0],[0,.5,np.sqrt(.75)]])
    rings=[np.zeros((1,2))]
    for radius,k in ((.11,6),(.22,12),(.33,18),(.44,24),(.55,30),(.66,36)):
        angle=np.arange(k)*2*np.pi/k
        rings.append(radius*np.column_stack([np.cos(angle),np.sin(angle)]))
    return np.asarray(center)+[0,23,13]+(np.vstack(rings)*[width/2,height/2])@basis

def align_popup_emitters(rig,detail,points,manifest,name):
    # The child lamp follows the hinge. Fixed bumper channels have no parent
    # motion and need the open position in vehicle space instead.
    from fresh_lights import lampmap,roles
    if not all((detail/('popup_'+s+'.glb')).exists() for s in 'lr'):return False
    goals={s:raised_center(rig,s) for s in 'lr'}
    require(np.linalg.norm(goals['l']*[-1,1,1]-goals['r'])<45,'asymmetric raised lights')
    for i,(h,k,*_) in lampmap(manifest,name).items():
        key=roles.get(h)
        if key in ('headlight_l','headlight_r') and k==127:
            side=key[-1]
            require(rig.names[rig.parents[rig.index(key)]]=='headlightcase_'+side+'f','detached pod')
            from details import read
            lens=detail/('popup_'+side+'_headlight_'+side+'.glb')
            width,height=116.,85.
            if lens.exists():
                extent=np.ptp(read(lens)[1]['POSITION'],axis=0)*1000
                width,height=np.clip(extent[:2],[85,60],[180,125])
            points[i:i+k,:3]=pod_face(rig.position(key),width,height)/1000
            continue
        if key in ('headlight_hi_l','headlight_hi_r') and k==1 and key in rig.names:
            side=key[-1]
            if rig.names[rig.parents[rig.index(key)]]=='headlightcase_'+side+'f':
                points[i,:3]=(rig.position('headlight_'+side)+[0,12,5])/1000
            continue
        if k!=1 or key not in ('headlight_m','headlight_m1','headlight_l','headlight_r','foglight_lf','foglight_rf','foglight_m','foglight_m1'):continue
        side='l' if points[i,0]<0 else 'r'
        center=goals[side].copy()
        if key in ('headlight_l','headlight_r'):
            center=rig.position(key)+[0,15,9]
        elif key.startswith('foglight'):center[1]-=65
        if np.linalg.norm(points[i,:3]*1000-center)<425:points[i,:3]=center/1000
    return True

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
                goal=raised_center(rig,side)
            elif main in lamps:goal=lamps[main][0].copy()
            if key.startswith('fog'):goal[1]-=80
            if popup:
                # The general move cap left flares 100-300 mm in front of
                # the raised lamp. Require a complete, mirror-checked pair.
                mirror=raised_center(rig,'l' if side=='r' else 'r')
                if (np.linalg.norm(raised_center(rig,side)*[-1,1,1]-mirror)<45
                        and old[0]*goal[0]>0 and min(old[1],goal[1])>1050
                        and np.all(abs(goal-old)<=[240,750,430])
                        and all(rig.names[i]==key+'_glass' for i,p in enumerate(rig.parents) if p==rig.index(key))):
                    out[key]=goal
                else:put(key,goal)
            elif old[1]>goal[1]+60:put(key,goal)
    if popup:
        for side in 'lr':
            key='headlight_hi_'+side
            if key in rig.names and rig.names[rig.parents[rig.index(key)]]=='headlightcase_'+side+'f':
                put(key,rig.position('headlight_'+side))
    if name=='elise':
        for side in 'lr':
            key='headlight_hi_'+side
            if key in lamps:put(key,lamps[key][0])
    if name=='amg_one' and 'brakelight_m' in lamps:
        put('brakelight_m',np.median(lamps['brakelight_m'],axis=0))
    # Shared flare profiles can leave a donor light outside the fitted lens.
    if name in ('r8','mustang_gt','ferrari_f8','supra_mk4','cam_zl1','enzo','lt765','amg_one','nsx_type_s','gr86','civic_fk8','mc20','jesko','viper_acr','gtr97','contgt'):
        for prefix in ('headlight_','headlight_hi_'):
            for side in 'lr':
                key=prefix+side
                if key not in lamps:continue
                if name in ('civic_fk8','mc20','gtr97','contgt') and prefix!='headlight_hi_':continue
                if name in ('lt765','nsx_type_s','gr86') and prefix!='headlight_':continue
                cloud=lamps[key]
                goal=cloud[0].copy() if len(cloud)==33 else np.median(cloud,axis=0)
                goal[1]-=112 if name in ('amg_one','nsx_type_s','mustang_gt','ferrari_f8','civic_fk8') else 58
                if name in ('ferrari_f8','amg_one','mc20'):
                    goal[1]-=115
                if name in ('gtr97','contgt'):goal[1]-=165
                if name in ('ferrari_f8','amg_one'):goal[1]-=85
                put(key,goal)
    if name in ('gtr_r35','rs6_avant','r34_v','contgt','eclips'):
        for side in 'lr':
            points=lamps.get('taillight_'+side)
            if points is None:continue
            center=np.median(points,axis=0)
            goal=points[np.argmin(np.linalg.norm(points-center,axis=1))].copy()
            goal[1]+=75 if name=='contgt' else 12
            put('taillight_'+side,goal)
            put('brakelight_'+side,goal)
    if name=='gtr97':
        # Duplicate middle bulbs overlap the two low beams on this donor.
        for k,s in [('headlight_m','l'),('headlight_m1','r')]:
            if 'headlight_'+s in lamps:
                put(k,lamps['headlight_'+s][0]+[0,-85,0])
    if name in ('lex_lfa','gr86','nsx_type_s','supra_gr'):
        # Select corresponding lens samples on both sides. Independent nearest
        # searches can choose opposite ends of a gap between LED segments.
        left, right = (lamps.get('taillight_'+s) for s in 'lr')
        if left is not None and right is not None and len(left) and len(right):
            avg = np.median(np.vstack((left*[-1,1,1],right)),axis=0)
            r = right[np.argmin(np.linalg.norm(right-avg,axis=1))]
            l = left[np.argmin(np.linalg.norm(left-r*[-1,1,1],axis=1))]
            if l[0]<0<r[0] and np.linalg.norm(l-r*[-1,1,1])<45:
                for side,point in [('l',l),('r',r)]:
                    goal = point.copy()
                    goal[1] += 12
                    put('taillight_'+side,goal)
                    put('brakelight_'+side,goal)
    # A single center brake flare should sit behind the cover, not the bumper.
    if ('brakelight_m' in rig.names and 'brakelight_l' not in rig.names
            and len(lamps.get('brakelight_m',()))==22):
        put('brakelight_m',rig.position('brakelight_m')+[0,240,0])
        for side in 'lr':
            key='taillight_'+side
            if key in rig.names:put(key,rig.position(key)+[0,110,0])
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
            aux=popup and max(abs(delta))>390 and key in ('headlight_m','headlight_m1','foglight_lf','foglight_rf','foglight_m','foglight_m1')
            if aux and (original[0]*want[0]<=0 or min(original[1],want[1])<1050):
                return {'review':'invalid popup auxiliary side'}
            if not aux and max(abs(delta))>245:
                if (max(abs(delta))>(440 if key.startswith("headlight_hi_") else 390) or original[0]*want[0]<=0 or abs(original[1])<1050
                        or np.linalg.norm(delta)>465 or not -300<want[2]<600):
                    return {'review':'beam displacement too large'}
            if np.linalg.norm(delta)<15:continue
            rig.move(key,delta,'popup_aux' if aux else 'anchor')
            changes[key]=[original.round(1).tolist(),want.round(1).tolist()]
        reread=Rig(data)
        for key,want in pair.items():
            require(np.linalg.norm(reread.position(key)-want)<15.1,'beam round trip')
        pending.append((path,data))
    if changes:
        for path,data in pending:path.write_bytes(data)
    return changes


