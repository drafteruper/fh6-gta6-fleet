"""Match source lid pivots to moving panels using vehicle coordinates in mm."""
import numpy as np
from details import read

def bind_lids(report,scene):
    pieces={a['name']:a for a in scene['pieces']}
    ends={k:-pieces[k]['origin'][2]*1000 for k in ('boot','bonnet') if k in pieces and pieces[k].get('origin')}
    swap=ends.get('boot',0)>250 and ends.get('bonnet',0)<-250
    keys={'boot':'bonnet','bonnet':'boot'} if swap else {'boot':'boot','bonnet':'bonnet'}
    targets={}
    for source,dest in keys.items():
        if dest not in ends:continue
        parts=[a for a in report['parts'] if a.get('on') in (source,source+'_mesh')]
        if swap:
            for a in parts:
                target=dest+'_mesh' if a['on'].endswith('_mesh') and dest+'_mesh' in pieces else dest
                a['_new_lid']=target
        panels=[]
        for a in parts:
            if a['finish']!='paint':continue
            _,attr,idx=read(a['file'])
            panels.append(attr['POSITION'][np.unique(idx)][:,[0,2,1]]*[1000,-1000,1000])
        raw=report['source_anchors'].get(source)
        if not panels or raw is None:continue
        v=np.vstack(panels)
        x,y,z=raw
        near=np.linalg.norm(v[:,1:]-[y,z],axis=1).min()
        edge=min(abs(v[:,1].min()-y),abs(v[:,1].max()-y))
        if near<=120 and edge<=160 and abs(x)<100 and ends[dest]*y>0 and abs(y-ends[dest])<1350:
            targets[dest]=[0,y,z]
        else:report['issues'].append(source+' pivot lacks panel agreement')
    for a in report['parts']:
        if '_new_lid' in a:a['on']=a.pop('_new_lid')
    report['lid_targets']=targets
    if swap:report['issues'].append('front and rear lid joints exchanged, verify opening direction')
