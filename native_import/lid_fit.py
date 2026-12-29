"""Match source lid pivots to moving panels using vehicle coordinates in mm."""
import numpy as np
from pathlib import Path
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
                target=dest+'_mesh' if dest+'_mesh' in pieces else nodes[dest]
                a['_new_lid']=target
        panels=[]
        for a in parts:
            if a['finish'] not in ('paint','carbon','glass','plastic'):continue
            _,attr,idx=read(a['file'])
            panels.append(attr['POSITION'][np.unique(idx)][:,[0,2,1]]*[1000,-1000,1000])
        raw=report['source_anchors'].get(source)
        if not panels:continue
        v=np.vstack(panels)
        # Long clamshells may include the diffuser and both side skirts.
        # Use the upper skin to find the hinge, not the longest skirt.
        if np.ptp(v[:,2])>530 and np.ptp(v[:,1])>1200:
            skin=v[(v[:,2]>v[:,2].max()-420)&(abs(v[:,0])<780)]
            if len(skin)>=60 and np.ptp(skin[:,0])>=620 and np.ptp(skin[:,1])>=450:
                v=skin
        # Conventional boot joints lift the rear edge. A short donor deck
        # may be closer to the latch than to a long replacement hatch hinge.
        # Only prefer the cabin edge on a wide, long rear panel. Reverse
        # clamshells use exchanged joints and keep their donor orientation.
        cabin_edge=(dest=='boot' and not swap and ends[dest]<0 and
                    np.ptp(v[:,1])>=800 and np.ptp(v[:,0])>=620 and v[:,1].max()<-200)
        if raw is not None:
            # The donor may be hinged on the opposite edge of the same panel.
            span=np.ptp(v[:,1])
            same=abs(raw[1]-ends[dest])<max(420,span*.56)
            if cabin_edge:
                same=abs(raw[1]-v[:,1].max())<=160
            end_distance=min(abs(v[:,1].min()-raw[1]),abs(v[:,1].max()-raw[1]))
            if (not same or end_distance>160 or abs(raw[0])>=100 or raw[1]*ends[dest]<=0 or
                    np.linalg.norm(v[:,1:]-raw[1:],axis=1).min()>120):raw=None
        if raw is None:
            # Only infer a pivot near an existing same-end donor hinge and
            # a full-width edge. Keep narrow trim and spoilers out of the fit.
            if np.ptp(v[:,0])<620 or np.ptp(v[:,1])<170:continue
            edge=min(np.percentile(v[:,1],[1,99]),key=lambda x:abs(x-ends[dest]))
            if cabin_edge:edge=np.percentile(v[:,1],99)
            strip=v[abs(v[:,1]-edge)<50]
            if len(strip)<12 or np.ptp(strip[:,0])<320 or abs(edge-ends[dest])>(1350 if cabin_edge else 1050):continue
            z=float(np.median(strip[:,2]))
            if z<v[:,2].max()-480:
                report['issues'].append(dest+' hinge below lid surface')
                continue
            raw=[0,float(edge),z]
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

def recover(report, scene, work):
    """Reattach source-labelled components merged by car-split when anchors were absent."""
    import trunks
    files=[p for p in (work/'cars').glob('*.glb') if not p.stem.endswith(('.hood','.trunk'))]
    if len(files)!=1:return
    doc,b=trunks.glb(files[0])
    from details import save
    bones={p['name'] for p in scene['pieces']}
    src=np.array(report['fit']['from'])
    target=np.array(report['fit']['to'])
    scale=np.array([-1.,1.,-1.])
    delta=(target-src)[[0,2,1]]*[1,1,-1]
    # car-split fits the yaw-corrected source, in metres.
    def keys(v):
        return np.ascontiguousarray(np.round(v.mean(1)*10000,0).astype('<i4')).view('V12').ravel()
    for label,joint in [('Hood','bonnet'),('Trunk','boot')]:
        node=next((x for x in (joint+'_mesh',joint) if x in bones),None)
        if not node or any(p.get('on') in (joint,joint+'_mesh') and p['finish']=='paint' for p in report['parts']):continue
        for mesh in doc['meshes']:
            if mesh.get('name')!=label:continue
            prim=mesh['primitives'][0]
            mat=doc['materials'][prim['material']]['name'].lower()
            if mat not in ('paint','plastic','rubber','glass','metal','carbon'):continue
            idx,t=trunks.triangles(doc,b,prim)
            v=t.view('<f4').reshape(-1,3,3)*scale+delta
            for part in list(report['parts']):
                if part.get('on') or part['finish']!=mat:continue
                base,a,faces=read(part['file'])
                actual=a['POSITION'][faces]
                sel=np.isin(keys(actual),keys(v))
                if sel.sum()<.97*len(idx) or sel.sum()>1.01*len(idx):continue
                if sel.all():
                    part['on']=node
                    continue
                name=node+'-recovered-'+part['name']
                path=work/'parts'/(name+'.glb')
                save(path,base,a,faces[sel])
                save(Path(part['file']),base,a,faces[~sel])
                part['triangles']=int((~sel).sum())
                report['parts'].append(dict(part,name=name,file=str(path),on=node,triangles=int(sel.sum())))


def line_panels(report, work):
    """Give single-skin moving lids an opaque underside without tinting glass."""
    from details import save
    for part in list(report['parts']):
        node=part.get('on')
        if node not in ('boot','boot_mesh','bonnet','bonnet_mesh'):continue
        if part['finish'] not in ('paint','carbon','plastic'):continue
        if part['name'].startswith('inner_lid_'):continue
        doc,attrs,faces=read(part['file'])
        xyz=attrs['POSITION']
        if np.ptp(xyz[:,0])<.24 or np.ptp(xyz[:,2])<.09:continue
        # Reverse the triangles and normals on a separate, matte material.
        # Existing interior sheets and coincident two-sided faces stay intact.
        tri=xyz[faces]
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        mask=np.linalg.norm(cross,axis=1)>1e-10
        sig=np.sort(faces,axis=1)
        _,inv,count=np.unique(sig,axis=0,return_inverse=True,return_counts=True)
        mask &= count[inv.ravel()]==1
        if not mask.any():continue
        back=faces[mask,::-1].copy()
        attrs['POSITION']=xyz-.0012*attrs['NORMAL']
        attrs['NORMAL']=-attrs['NORMAL']
        path=work/('inner_lid_'+Path(part['file']).stem+'.glb')
        save(path,doc,attrs,back)
        report['parts'].append(dict(name=path.stem,file=str(path),on=node,
                                    finish='rubber',triangles=len(back)))


def fit_bonnet_options(plan, donor, pivot):
    """Keep the replacement hood visible when the donor selects a tuning slot."""
    import re
    from pathlib import Path
    x, y, z = pivot
    # The main shell uses vehicle coordinates. Tuning parts use hinge-local
    # glTF coordinates in metres, with vehicle forward along negative Z.
    parts = []
    for edit in plan['models'][0]['edits']:
        for part in edit.get('add', []):
            if part.get('bone') != 'bonnet_mesh':
                continue
            m = list(part['matrix'])
            m[12] -= x / 1000
            m[13] -= z / 1000
            m[14] += y / 1000
            parts.append(dict(part, matrix=m))
    if not parts:
        raise ValueError('No fitted hood geometry for optional slots')
    options = {}
    for path in plan['empty']:
        stem = Path(path).stem
        if re.fullmatch(re.escape(donor) + '_bonnet_[0-9]+_hi', stem):
            options[path] = stem[:-3]
    for path, bone in options.items():
        variants = [path[:-7] + suffix for suffix in ('_hi.zft', '_mid.zft', '.zft')]
        copies = [dict(part, bone=bone) for part in parts]
        plan['models'].append(dict(entries=variants, edits=[
            dict(bones=[bone], remove=True, add=copies)]))
    plan['empty'] = [path for path in plan['empty'] if path not in options]
