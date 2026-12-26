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
        if np.any(np.ptp(cloud,0)>[230,180,155]) or cloud[:,1].min()<1100:return {}
        if np.ptp(cloud[:,0])>90:
            # Prefer a physical bulb to the empty space between a pair.
            cloud=min(parts,key=lambda t:abs(t[:,:,0].mean())).reshape(-1,3)
        goal=np.median(cloud,0)
        if goal[0]*sign<280:return {}
        result['headlight_'+side]=goal
    if max(abs(result['headlight_l']*[-1,1,1]-result['headlight_r']))>28:return {}
    return result

def fit_beams(files,detail):
    # Popup optical centers are set in the closed hinge frame during binding.
    if (detail/"popup_l.glb").exists() and (detail/"popup_r.glb").exists():return {}
    pair=targets(detail)
    if not pair:return {}
    changes={};pending=[]
    for path in files:
        data=bytearray(path.read_bytes())
        rig=Rig(data)
        if not set(pair)<=set(rig.names):return {'review':'missing beam joints'}
        for key,want in pair.items():
            original=rig.position(key)
            delta=want-original
            if max(abs(delta))>245:return {'review':'beam displacement too large'}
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

