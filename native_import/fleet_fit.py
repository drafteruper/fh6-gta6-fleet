from pathlib import Path
"""Conservative fleet rules, dimensions in mm."""
import numpy as np
from details import read,save
from cabin_check import surface,clearance
from trunks import glb,triangles
from fit import require

def screen(spec):
    cfg=dict(spec)
    if cfg.get('lock_donor'):return cfg
    from importer import tunnel
    from popup import pivots
    donor=cfg['donor']
    if pivots(tunnel.find_fh6_zip(cfg['source'])):
        cfg['donor']='cheetah2'
        cfg['popup']=True
        return cfg
    # Vitello derivatives fail the runtime vehicle lookup on the 55-car build.
    # Coquette 2 has no boot joint. Avoid static trunks unless explicitly
    # requested. Keep locked donors and popup selection authoritative.
    if donor=='coquette2' and not cfg.get('allow_static_lid'):
        cfg['donor']='carbonizzare'
    if donor=='vitello' or (donor=='banshee' and cfg.get('side_hinge')):
        cfg['donor']='tempesta'
    if donor=='vamos' and not cfg.get('classic_wheels'):cfg['donor']='penumbra'
    if donor=='infernus2' and cfg.get('side_hinge') and not cfg.get('vertical_doors'):
        cfg['donor']='penumbraff'
    if donor=='mambagt' and not cfg.get('allow_spare_wheel'):
        cfg['donor']='penumbra'
    if donor=='transgressor' and not cfg.get('classic_wheels'):
        cfg['donor']='drafter'
    return cfg

def seating(detail,report,cfg):
    anchors=report.get('source_anchors') or {}
    if not cfg.get('auto_cabin',True) or 'steeringwheel' not in anchors:return
    roof=surface(detail)
    offsets=dict(cfg.get('offset_mm',{}))
    for joint in ('seat_dside_f','seat_pside_f'):
        if joint not in anchors or any(offsets.get(joint,[])) or cfg.get('seat_forward_mm'):continue
        seat=np.array(anchors[joint],float)
        reach=anchors['steeringwheel'][1]-seat[1]
        dy=float(np.clip(reach-270,-110,0)) if 100<reach<235 else 0.
        if 440<reach<650:
            forward=min(95.,reach-420)
            headroom=clearance(roof,seat+[0,forward,0]) if len(roof) else None
            if headroom is not None and headroom>=825:dy=float(forward)
        dx=-np.sign(seat[0])*24 if 180<abs(seat[0])<300 and dy else 0.
        h=clearance(roof,seat+[dx,dy,0]) if len(roof) else None
        dz=max(-55,min(0,h-(865 if dx else 820))) if h and 730<h<920 else 0
        # Low sports cabins on this donor can place the hub at eye level.
        # Leave taller cabins and manual offsets alone. Keep roof margin.
        hub_height=anchors['steeringwheel'][2]-seat[2]
        if cfg.get('donor')=='carbonizzare' and h and 930<h<980 and 490<hub_height<540:
            dz=min(60.,h-880.,hub_height-435.)
        offsets[joint]=[float(dx),dy,float(dz)]
    cfg['offset_mm']=offsets

def recover_carbon(work,report,spec):
    if report['orientation']['quarterTurns']%2:return
    doc,b=glb(next((work/'cars').glob('*.glb')))
    shift=np.asarray(report['fit']['to'])-report['fit']['from']
    folder=work/'detail'
    template=folder/'plastic.glb'
    if not template.exists():return
    base,attrs,idx=read(template)
    # Carbon side blades share the donor plastic shader, sometimes a cutout.
    # Only rebind source-confirmed body panels on both sides behind the doors.
    key=lambda x:np.rint(x*1000).astype('<i4').reshape(-1,3).view('V12').ravel()
    centers=attrs['POSITION'][idx].mean(1)
    found=np.zeros(len(idx),bool)
    for mesh in doc['meshes']:
        if mesh['name']!='Body':continue
        for prim in mesh['primitives']:
            if doc['materials'][prim['material']]['name']!='Carbon':continue
            _,raw=triangles(doc,b,prim)
            t=raw.view('<f4').reshape(-1,3,3)*[-1,1,-1]+shift[[0,2,1]]*[1,1,-1]
            found |= np.isin(key(centers),key(t.mean(1)))
    limit=abs(report['modelWheels'][2]['centre'][1])
    y=centers[:,2]
    side=found & (abs(centers[:,0])>.81) & (y>.18) & (y<limit-.28)
    for sign in (-1,1):
        pts=centers[side & (centers[:,0]*sign>0)]
        if len(pts)<40 or np.ptp(pts[:,1])<.26 or np.ptp(pts[:,2])<.24:return
    if spec.get('rear_carbon_frame'):
        # Include the upper carbon sail panels around the filler and rear screen.
        upper=found & (centers[:,1]>.245) & (y>.28) & (y<1.65)
        require(all(np.sum(upper & (centers[:,0]*sign>.7))>40 for sign in (-1,1)), 'missing upper carbon')
        side |= upper
        # Keep the surround attached to the hatch, leaving the window glass untouched.
        trim=next(a for a in report['parts'] if Path(a['file']).stem=='boot_mesh-plastic')
        path=Path(trim['file'])
        doc2,attr2,idx2=read(path)
        faces2=np.vstack([idx2,idx2[:,::-1]])
        save(path,doc2,attr2,faces2)
        trim.update(finish='rubber',look='rubber',triangles=len(faces2))
    if side.all() or not any(a['file']==str(template) for a in report['parts']):return
    original=next(a for a in report['parts'] if a['file']==str(template))
    save(template,base,attrs,idx[~side])
    original['triangles']=int((~side).sum())
    path=folder/'carbon_blades.glb'
    faces=np.vstack([idx[side],idx[side,::-1]])
    save(path,base,attrs,faces)
    report['parts'].append(dict(name=path.stem,file=str(path),finish='rubber',triangles=len(faces),on=None))

