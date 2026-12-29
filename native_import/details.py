"""Prepare the simple, indexed, single-primitive GLBs emitted by car-split."""
import json,struct,copy
from pathlib import Path
import numpy as np
from fit import require

def read(file):
    data=Path(file).read_bytes()
    require(data[:4]==b'glTF','wrong geometry format')
    offset=20+struct.unpack_from('<I',data,12)[0]
    doc=json.loads(data[20:offset])
    blob=data[offset+8:]
    prim=doc['meshes'][0]['primitives'][0]
    def accessor(i):
        a=doc['accessors'][i];v=doc['bufferViews'][a['bufferView']]
        require(not v.get('byteStride'),'interleaved geometry')
        dt={5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]
        components={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        return np.frombuffer(blob,dtype=dt,count=a['count']*components,offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,components).copy()
    attrs={k:accessor(i) for k,i in prim['attributes'].items()}
    return doc,attrs,accessor(prim['indices']).reshape(-1,3)

def save(path,doc,attrs,idx):
    doc=copy.deepcopy(doc);pr=doc['meshes'][0]['primitives'][0]
    used,rev=np.unique(idx.ravel(),return_inverse=True)
    blob=bytearray()
    for a,ar in [(i,attrs[k][used]) for k,i in pr['attributes'].items()]+[(pr['indices'],rev.astype(idx.dtype))]:
        acc=doc['accessors'][a];v=doc['bufferViews'][acc['bufferView']]
        v.update(byteOffset=len(blob),byteLength=ar.nbytes);acc.update(count=len(ar),byteOffset=0)
        for key,op in [('min',np.min),('max',np.max)]:
            if key in acc:acc[key]=np.atleast_1d(op(ar,axis=0)).tolist()
        blob.extend(ar.tobytes());blob.extend(bytes(-len(blob)%4))
    doc['buffers'][0]['byteLength']=len(blob)
    text=json.dumps(doc,separators=(',',':')).encode();text+=b' '*(-len(text)%4)
    path.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(text)+len(blob),len(text),0x4E4F534A)+text+struct.pack('<II',len(blob),0x004E4942)+blob)

def prepare(report,scene,dest,spec):
    dest.mkdir(parents=True,exist_ok=False)
    bones={x['name'] for x in scene['pieces']}
    parts=[]; targets={}; issues=[]; shell=[]; doors={}; fixed=0
    removed=0; extra=0
    for part in report['parts']:
        doc,a,idx=read(part['file']);v=a['POSITION']
        require(np.isfinite(v).all(),'nonfinite vertices')
        normal=a['NORMAL'];length=np.linalg.norm(normal,axis=1)
        bad=~np.isfinite(length)|(length<.01)
        if bad.any():
            tri=v[idx];faces=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            sm=np.zeros_like(v)
            for j in range(3):np.add.at(sm,idx[:,j],faces)
            normal[bad]=sm[bad];fixed+=int(bad.sum())
        length=np.linalg.norm(normal,axis=1)
        normal[length<1e-9]=[0,1,0]
        normal/=np.linalg.norm(normal,axis=1)[:,None]
        pos=v[:,[0,2,1]]*[1000,-1000,1000]
        on=part.get('on');finish=part['finish']
        if finish in ('paint','plastic','metal'):shell.append(pos[idx])
        if on in ('door_dside_f','door_pside_f','door_dside_r','door_pside_r') and finish=='paint':doors[on]=pos
        if on and on not in bones:issues.append('missing attachment '+on)
        if finish=='taillight' and not on:
            from exterior_checks import roof_panels
            roof=roof_panels(pos,idx)
            if roof.any():
                look=next((b for b in ('window_lr','window_quarter_lr','windscreen_r','windscreen') if b in bones),None)
                require(look and 'bodyshell' in bones,'roof glass needs a body and window material')
                path=dest/(part['name']+'_roof.glb')
                save(path,doc,a,idx[roof])
                parts.append(dict(part,name=path.stem,file=str(path),finish='plastic',look='plastic',
                                  on='bodyshell',triangles=int(roof.sum())))
                report['roof_material']={'finish':'plastic','triangles':int(roof.sum())}
                idx=idx[~roof]
                if not len(idx):continue
        groups=[('',idx)]
        if finish in ('headlight','taillight'):
            left=pos[idx,0].mean(1)<0
            groups=[('l',idx[left]),('r',idx[~left])]
        for side,faces in groups:
            if not len(faces):continue
            node=dict(part)
            name=part['name']+('_'+side if side else '')
            if side:
                choices=[finish+'_'+side,('brakelight_' if finish=='taillight' else 'headlight_hi_')+side]
                look=next((x for x in choices if x in bones),None)
                if look:
                    node['look']=look
                    if not on:
                        node['on']=look
                        targets[look]=np.median(pos[np.unique(faces)],axis=0).tolist()
                else:issues.append('no side-specific material '+name)
            if spec.get('two_sided_doors') and finish=='paint' and on in doors:
                extra+=len(faces)
                faces=np.vstack([faces,faces[:,::-1]])
            file=dest/(name+'.glb');save(file,doc,a,faces)
            node.update(file=str(file),name=name,triangles=len(faces));parts.append(node)
    require(sum(x['triangles'] for x in parts if not x.get('guide'))+removed-extra==sum(x['triangles'] for x in report['parts']),'lost faces')
    if spec['model'] in ('gr86','gtr_r35'):
        from compartments import compartments
        for mat,attrs,tris in compartments(spec['model']):
            template=next(x for x in parts if x['finish']==mat and not x.get('on'))
            base,_,idx=read(template['file'])
            file=dest/('bay_'+mat+'.glb')
            require(tris.max()<=np.iinfo(idx.dtype).max,'too many bay vertices')
            save(file,base,attrs,tris.astype(idx.dtype))
            parts.append(dict(name=file.stem,finish=mat,file=str(file),triangles=len(tris),on=None))
    from badges import add,relief
    add(parts,dest,spec['model'],issues)
    relief(parts,dest,spec['model'],issues)
    if shell:
        skin=np.concatenate(shell)
        for key,sign in [('plate_f',1),('plate_r',-1)]:
            targets[key]={'surface':skin,'sign':sign}
    for door,pts in doors.items():
        # Keep the same opening direction. Align the pivot with the forward edge of the painted panel.
        front=np.percentile(pts[:,1],98)
        edge=pts[pts[:,1]>=front-25]
        targets[door]=[float(np.median(edge[:,0])),float(front),None]
    report['parts']=parts
    report['anchors']=targets;report['issues']=issues;report['normal_repairs']=fixed
    return report

def anchors(rig,report,profile):
    result={}
    targets=dict(report.get('anchors',{}))
    targets.update({n:v for n,v in report.get('source_anchors',{}).items() if n.startswith('door_')})
    # A rejected source anchor must not re-enter via the original split.
    if 'lid_targets' in report:
        for joint in ('bonnet','boot'):targets.pop(joint,None)
    targets.update(report.get("lid_targets",{}))
    # Allow long donor-to-source travel only for a complete mirrored pair of pods.
    pod_keys=['headlightcase_lf','headlightcase_rf','headlight_l','headlight_r']
    long_pods=False
    if profile.get('popup') and all(k in targets and k in rig.names for k in pod_keys):
        p=np.asarray([profile.get('anchor_mm',{}).get(k,targets[k]) for k in pod_keys],float)
        if p.shape==(4,3) and np.isfinite(p).all():
            offset=p-np.array([rig.position(k) for k in pod_keys])
            rel=p[2:]-p[:2]
            long_pods=(np.max(abs(p[::2]*[-1,1,1]-p[1::2]))<15 and
                       np.all(p[::2,0]<-250) and np.all(p[:,1]>1100) and
                       np.max(abs(offset[:,0]))<220 and np.max(abs(offset[:,2]))<240 and
                       np.max(abs(offset[:,1]))<=620 and np.all((rel[:,1]>40)&(rel[:,1]<360)) and
                       np.all((rel[:,2]<0)&(rel[:,2]>-260)) and np.max(abs(rel[:,0]))<110)

    for name,value in sorted(targets.items(),key=lambda item:rig.names.index(item[0]) if item[0] in rig.names else len(rig.names)):
        if name not in rig.names:continue
        old=rig.position(name)
        if name in profile.get('anchor_mm',{}):value=profile['anchor_mm'][name]
        if isinstance(value,dict):
            from lighting import mount,recess
            target=old.copy()
            inset=recess(value['surface'],old[2]) if name=='plate_r' else None
            if inset:
                target[2],y=inset
                if profile['model']=='gtr_r35':y=mount(value['surface'],-1,target[2])-3
            else:
                if name=='plate_r' and profile['model']=='gr86':target[2]=260
                y=mount(value['surface'],value['sign'],target[2])
            if y is None:
                report['issues'].append(name+' no consistent mounting surface')
                continue
            target[1]=y
        else:target=np.array([old[i] if x is None else x for i,x in enumerate(value)])
        if name in profile.get('anchor_mm',{}):target=np.array(profile['anchor_mm'][name],float)
        limit=350
        if profile.get("side_hinge") and name.startswith("door_"):limit=445
        if profile.get("popup") and name in ("headlightcase_lf","headlightcase_rf"):limit=500
        if profile.get("popup") and name in ("headlight_l","headlight_r"):limit=450
        if long_pods and name in pod_keys:limit=620
        if max(abs(target-old))>limit and name not in report.get("lid_targets",{}):
            result[name]=['review',old.tolist(),target.tolist()]
            continue
        result[name]=['paired_popup' if long_pods and name in pod_keys else name,old.tolist(),target.tolist()]
    if 'plate_r' in result and result['plate_r'][0]!='review':
        center=np.array(result['plate_r'][2])
        for name in ['platelight','platelight1']:
            if name not in rig.names:continue
            old=rig.position(name)
            goal=np.array(profile.get('anchor_mm',{}).get(name,center+[old[0],-8,81]),float)
            if np.max(abs(goal-old))<350:result[name]=[name,old.tolist(),goal.tolist()]
    return result







