"""Match source lid pivots to moving panels using vehicle coordinates in mm."""
import numpy as np
from details import read

def bind_lids(report,scene):
    pieces={a['name']:a for a in scene['pieces']}
    # Some donors export only a render child. Its world origin is the hinge.
    nodes={key:next((k for k in (key,key+'_mesh') if pieces.get(k,{}).get('origin')),None)
           for key in ('boot','bonnet')}
    ends={key:-pieces[node]['origin'][2]*1000 for key,node in nodes.items() if node}
    swap=ends.get('boot',0)>250 and ends.get('bonnet',0)<-250
    keys={'boot':'bonnet','bonnet':'boot'} if swap else {'boot':'boot','bonnet':'bonnet'}
    targets={}
    for source,dest in keys.items():
        if dest not in ends:continue
        parts=[a for a in report['parts'] if a.get('on') in (source,source+'_mesh')]
        if swap:
            for a in parts:
                target=dest+'_mesh' if a['on'].endswith('_mesh') and dest+'_mesh' in pieces else nodes[dest]
                a['_new_lid']=target
        panels=[]
        for a in parts:
            if a['finish']!='paint':continue
            _,attr,idx=read(a['file'])
            panels.append(attr['POSITION'][np.unique(idx)][:,[0,2,1]]*[1000,-1000,1000])
        raw=report['source_anchors'].get(source)
        if not panels:continue
        v=np.vstack(panels)
        if raw is None:
            # Only infer a pivot near an existing same-end donor hinge and
            # a full-width edge. Keep narrow trim and spoilers out of the fit.
            if np.ptp(v[:,0])<740 or np.ptp(v[:,1])<300:continue
            edge=min(np.percentile(v[:,1],[1,99]),key=lambda x:abs(x-ends[dest]))
            strip=v[abs(v[:,1]-edge)<50]
            if len(strip)<12 or np.ptp(strip[:,0])<620 or abs(edge-ends[dest])>720:continue
            raw=[0,float(edge),float(np.median(strip[:,2]))]
            report['issues'].append(dest+' hinge inferred from panel edge')
        x,y,z=raw
        near=np.linalg.norm(v[:,1:]-[y,z],axis=1).min()
        edge=min(abs(v[:,1].min()-y),abs(v[:,1].max()-y))
        if near<=120 and edge<=160 and abs(x)<100 and ends[dest]*y>0 and abs(y-ends[dest])<1350:
            targets[dest]=[0,y,z]
        else:report['issues'].append(source+' pivot lacks panel agreement')
    for a in report['parts']:
        if '_new_lid' in a:a['on']=a.pop('_new_lid')
    if swap:
        # A source boot now sits on the rear bonnet joint. Never apply that
        # source boot coordinate to the front storage joint as a fallback.
        report['swapped_lids']=True
    report['lid_targets']=targets
    if swap:report['issues'].append('front and rear lid joints exchanged, verify opening direction')
