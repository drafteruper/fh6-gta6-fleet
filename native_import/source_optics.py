"""Match named source optics to exact spans of converted triangles before fitting."""
from pathlib import Path
import re,struct,zipfile,json
import numpy as np
from trunks import glb,triangles

def records(f,extended=False):
    shifts=dict(translated_boxes(f)) if extended else {}
    if f[:4]!=b'burG' or len(f)<20:return
    mats={}
    for j in range(struct.unpack_from('<I',f,16)[0]):
        tag,_,k,i,l,_=struct.unpack_from('<4s5I',f,20+j*24)
        if tag not in (b'ItaM',b'hseM') or f[k:k+4]!=b'emaN':continue
        n=struct.unpack_from('<H',f,k+4)[0]>>4
        a=k+struct.unpack_from('<H',f,k+6)[0]
        name=f[a:a+n].decode('ascii','replace')
        if tag==b'ItaM' and f[k+8:k+12]==b'  dI':
            mats[struct.unpack_from('<I',f,k+8+struct.unpack_from('<H',f,k+14)[0])[0]]=name
        elif tag==b'hseM' and 'LODS0' in name.upper() and f[k+8:k+12]==b'xoBB' and l>=50:
            box=np.frombuffer(f,'<f4',6,k+8+struct.unpack_from('<H',f,k+14)[0]).reshape(2,3)
            mat=mats.get(struct.unpack_from('<H',f,i+2)[0],'')
            count=struct.unpack_from('<I',f,i+46)[0]
            if mat and count and np.isfinite(box).all():yield name,mat,count,box+shifts.get(i,0)

def spans(idx):
    a=idx.reshape(-1,3)
    cut=np.flatnonzero(np.maximum.accumulate(a.max(1))[:-1]<np.minimum.accumulate(a.min(1)[::-1])[::-1][1:])+1
    return np.r_[0,cut,len(a)]

def role(mat):
    m=mat.lower()
    if m.startswith(('gls','glass')):return 'lens'
    if not m.startswith(('lights_', 'light_', 'emiss')):return None
    return {'tail':'tail','br':'brake','brake':'brake','rev':'reverse','rv':'reverse',
            'fog':'fog','head':'head','hi':'high','drl':'drl','high':'high','highbeam':'high','turn':'turn','marker':'marker','tailbr':'tail_brake'}.get(m.split('_')[-1],'unspecified')

def optical_role(mat,path):
    m=mat.lower()
    base=path.lower().split('/')[-1]
    front='headlight' in base
    if base.startswith(('glasslhl','glassrhl')) and role(mat)=='lens':return 'frontglass'
    if base.startswith(('glassltl','glassrtl')) and role(mat)=='lens':return 'outerglass'
    if base.startswith('glassctl') and role(mat)=='lens':return 'lidglass'
    if front:
        token=m.partition('|')[0]
        if token in ('gls_lightbulb_head1','lights_smooth_ch1_hl'):return 'head'
        if token in ('gls_lightbulb_head2','lights_smooth_ch1_highbeam','lights_smooth_ch1_hb'):return 'high'
        if token in ('gls_lightbulbcustom_daytime','lights_smooth_ch1_drl'):return 'drl'
    if front and m.startswith('gls_sealedbeam_'):return 'frontglass'
    if front and m=='gls_lightbulb' and 'bulbs' in base:return 'head'
    if front and m.endswith(('_custom_dl+turn','_custom_drl')):return 'drl'
    if front and m=='lbk_smoothchrome_custom_hb':return 'head'
    if front and m=='gls_lightbulb_custom_hb':return 'projector'
    if m.endswith('_headhigh'):return 'head'
    if m.endswith('_custom_tailbr'):return 'tail'
    if m.endswith('_re'):return 'reverse'
    if m.startswith(('lights_bump_ch1','lights_ch1bump_ch1lmask','lights_ch2bump_ch1lmask','lights_smooth_ch1_a','lights_smooth_ch1_b')) and re.match(r'(head|tail)light[lr]_a',base):
        return 'head' if front else 'tail'
    if m in ('lbk_drl','lbk_smoothchrome_drl'):return 'drl' if front else 'tail'
    if m in ('lbk_headlight','headlight','lbk_prjector_hl'):return 'head'
    if m=='lbk_prjector_hb':return 'high'
    if m in ('lbk_brakest_taillights','lbk_standardch1_hl_brake','lights_smooth_ch1_tailbr'):return 'brake'
    if m in ('lbk_reverse','lights_smooth_ch1_re'):return 'reverse'
    if m in ('emitter_ch1','lights_smooth_ch1','lbk_standardch1_hl') and re.match(r'(head|tail)light[lr]_a',base):
        return 'head' if front else 'tail'
    if m=='gls_projector' and front:return 'projector'
    if m=='lights_smooth_ch1_drl_a':return 'drl'
    return role(mat)

def translated_boxes(f):
    bones=[]
    for j in range(struct.unpack_from('<I',f,16)[0]):
        tag,_,_,i,l,_=struct.unpack_from('<4s5I',f,20+j*24)
        if tag==b'lekS':
            k=i+2
            for _ in range(struct.unpack_from('<H',f,i)[0]):
                k+=4+struct.unpack_from('<I',f,k)[0]
                parent=struct.unpack_from('<h',f,k)[0];k+=6
                mat=np.frombuffer(f,'<f4',16,k).reshape(4,4);k+=64
                if parent>=0:mat=mat@bones[parent]
                bones.append(mat)
        if tag==b'hseM' and l>=50:
            bone=struct.unpack_from('<H',f,i+8)[0]
            if bone<len(bones) and np.allclose(bones[bone][:3,:3],np.eye(3),atol=.00002):
                yield i,bones[bone][3,:3]

def scan(archive,source,extended=False):
    j,b=glb(source)
    arrays=[]
    for mi,m in enumerate(j['meshes']):
        for pi,prim in enumerate(m['primitives']):
            idx,raw=triangles(j,b,prim)
            arrays.append((mi,pi,j['materials'][prim['material']]['name'],raw.view('<f4').reshape(-1,3,3),spans(idx)))
    cache={}
    def options(count):
        if count not in cache:
            items=[];bounds=[]
            for mi,pi,finish,v,cuts in arrays:
                for start in cuts[np.isin(cuts+count,cuts)]:
                    t=v[start:start+count]
                    items.append((mi,pi,finish,int(start)))
                    bounds.append([t.min((0,1)),t.max((0,1))])
            cache[count]=items,np.array(bounds)
        return cache[count]
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for path in z.namelist():
            if not re.search(r'/(primarylights|secondarylights)/[^/]+_a\.modelbin$',path,re.I):continue
            for name,mat,count,box in records(z.read(path),extended):
                fn=optical_role(mat,path) if extended else role(mat)
                if not fn:continue
                items,boxes=options(count)
                hit=[] if not items else [items[k] for k in np.flatnonzero(np.max(abs(boxes-box),axis=(1,2))<=.00015)]
                if fn=='lidglass' and len(hit)>1 and count<=3000:
                    # Distinguish adjacent spans sharing the same extreme vertices.
                    def mirrored(item):
                        mi,pi,_,start=item
                        v=next(a for x,y,_,a,_ in arrays if x==mi and y==pi)
                        centers=v[start:start+count].mean(1)
                        left=centers[centers[:,0]<0]*[-1,1,1]
                        right=centers[centers[:,0]>=0]
                        if not len(left) or len(left)!=len(right):return False
                        for i in range(0,len(left),64):
                            dist=np.max(abs(left[i:i+64,None,:]-right),axis=2)
                            if not np.all((dist<.00002).sum(1)==1):return False
                        return True
                    candidates=[t for t in hit if mirrored(t)]
                    if len(candidates)==1:hit=candidates
                row=dict(file=path,mesh=name,material=mat,role=fn,triangles=count,candidates=len(hit))
                if len(hit)==1:
                    mi,pi,finish,start=hit[0]
                    row.update(mesh_index=mi,primitive=pi,finish=finish,start=start)
                rows.append(row)
    # Separate auxiliary optics behind a dedicated clear outer cover.
    if any(r['role']=='frontglass' and not r['material'].lower().startswith('gls_sealedbeam_') and 'start' in r for r in rows):
        for r in rows:
            if r['role']=='frontglass' and r['material'].lower().startswith('gls_sealedbeam_'):r['role']='projector'
    # Two labels must never claim the same faces.
    for row in rows:
        if 'start' not in row:continue
        for other in rows:
            if other is row or 'start' not in other:continue
            if (row['mesh_index'],row['primitive'])!=(other['mesh_index'],other['primitive']):continue
            if row['start']<other['start']+other['triangles'] and other['start']<row['start']+row['triangles']:
                row['overlap']=True
    return rows

def matched(row):
    return 'start' in row and not row.get('overlap')

def bind(report,scene,dest,spec):
    """Recompute all source bindings. Reject missing or ambiguous matches before writing."""
    from fit import require
    from details import read,save
    archive=spec['source']
    source=dest.parent/'cars'/(archive+'.glb')
    from importer import tunnel
    extended=True
    rows=scan(tunnel.find_fh6_zip(archive),source,extended)
    (dest.parent/'optics.json').write_text(json.dumps(rows,indent=2))

    bones={x['name'] for x in scene['pieces']}
    j,b=glb(source)
    fit=report['fit']
    shift=(np.asarray(fit['to'])-fit['from'])*1000
    require(np.allclose(fit['scale'],1),'optics require native scale')
    # Tinted lighting glass can share a file with opaque trim and patterned metal.
    # Require the entire lit pair, independently of those unrelated surfaces.
    lit_pair=any(r['role']=='outerglass' and r['material']=='gls_tintlit' for r in rows)
    bins={};points=[];labels=[]
    for row in rows:
        role_name=row['role']
        if not matched(row) or role_name not in ('head','drl','high','tail','brake','reverse','lens','frontglass','outerglass','lidglass','projector'):continue
        if lit_pair and role_name=='outerglass' and row['material']!='gls_tintlit':continue
        if extended and role_name=='lens':
            # Identify glass that was grouped with opaque lamp materials.
            if row['finish'] not in ('Metal','Taillight','Headlight'):continue
            name=Path(row['file']).stem.lower()
            if name.startswith(('headlightl_', 'headlightr_')):role_name='frontglass'
            elif name.startswith(('taillightl_', 'taillightr_')):role_name='innerglass'
            else:continue
        if role_name=='lens' and row['finish']!='Taillight':continue
        prim=j['meshes'][row['mesh_index']]['primitives'][row['primitive']]
        _,raw=triangles(j,b,prim)
        a=row['start'];t=raw.view('<f4').reshape(-1,3,3)[a:a+row['triangles']]
        for face in t[:,:,[0,2,1]]*[-1000,1000,1000]+shift:
            bins.setdefault(tuple(np.floor(face.mean(0)).astype(int)),[]).append(len(points))
            points.append(face);labels.append(role_name)
    used=set();changes=[];counts={}
    sides={'head':'headlight_{}','drl':'drlight_{}f','high':'headlight_hi_{}','tail':'taillight_{}',
           'brake':'brakelight_{}','reverse':'reversinglight_{}','lens':'taillight_{}_glass'}
    if extended:
        sides.update(frontglass='headlight_{}_glass',outerglass='taillight_{}_glass',lidglass='taillight_{}_glass',projector='headlight_{}_glass')
        for category,alternate in [('outerglass','brakelight_{}_glass'),('lidglass','brakelight_{}_glass')]:
            if not all(sides[category].format(x) in bones for x in 'lr'):sides[category]=alternate
    for k in ('outerglass','lidglass','frontglass','projector'):
        for opt in (sides[k],'taillight_{}_glass','headlight_{}_glass','window_lr','windscreen'):
            if all(opt.format(side) in bones for side in 'lr'):
                sides[k]=opt
                break
    sides['innerglass']=sides['outerglass']
    for label,alternate in [('drl','head'),('high','head'),('brake','tail')]:
        if not all(sides[label].format(x) in bones for x in 'lr'):
            sides[label]=sides[alternate]
    from itertools import permutations
    perms=np.array(list(permutations(range(3))))
    for part in report['parts']:
        if part.get('guide') or part['finish'] not in ('metal','headlight','taillight','glass','plastic'):continue
        if part.get('on') and not part['on'].startswith(('headlight','taillight','boot','bonnet','bodyshell') if extended else ('headlight','taillight')):continue
        doc,attrs,idx=read(part['file'])
        v=attrs['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
        centers=v[idx].mean(1)
        cells=np.floor(centers).astype(int)
        groups={}
        for i,c in enumerate(cells):
            if abs(c[1])<1050 or c[2]<-350:continue
            candidates=bins.get(tuple(c),())
            if np.min(abs(centers[i]-np.round(centers[i])))<.002:
                from itertools import product
                candidates=[k for cell in product(*[range(int(np.floor(t-.002)),int(np.floor(t+.002))+1) for t in centers[i]]) for k in bins.get(cell,())]
            if not candidates:continue
            found=[k for k in candidates if k not in used and np.min(np.max(abs(points[k][perms]-v[idx[i]]),axis=(1,2)))<.02]
            if not found or len({labels[k] for k in found})!=1:continue
            k=found[0];used.add(k)
            side='l' if v[idx[i],0].mean()<0 else 'r'
            label=labels[k]
            groups.setdefault((label,side),[]).append(i)
        if groups:changes.append((part,doc,attrs,idx,groups))
    for part,doc,attrs,idx,groups in changes:
        for key,ids in groups.items():counts[key]=counts.get(key,0)+len(ids)
    print('Optics matched',counts,'of',len(points),flush=True)
    # Each optical function must match completely on both sides. A missing
    # high beam, for example, must not prevent a verified brake pair.
    accepted={};skipped={}
    for label,pattern in sides.items():
        a,both=counts.get((label,'l'),0),counts.get((label,'r'),0)
        expected=labels.count(label)
        if not expected:continue
        if not (a>0 and a==both and 2*a==expected):
            skipped[label]='partial or asymmetric'
        elif not all(pattern.format(side) in bones for side in 'lr'):
            skipped[label]='no paired donor material'
        else:accepted[label]=expected
    inferred={}
    if 'outerglass' not in accepted and all(sides['outerglass'].format(x) in bones for x in 'lr'):
        from exterior_checks import rear_strip
        pair=[]
        for side in 'lr':
            part=next((a for a in report['parts'] if a['name']=='taillight_'+side),None)
            if part is None:break
            doc,attrs,idx=read(part['file'])
            pos=attrs['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
            strip=rear_strip(pos,idx,side)
            if strip is None and spec['donor']=='zorrusso':
                strip=round_lens_shells(pos,idx)
            if strip is None:break
            mask=strip[0].copy()
            entry=next((t for t in changes if t[0] is part),None)
            if entry:
                for (kind,_),ids in entry[4].items():
                    if kind in accepted:mask[ids]=False
            if not mask.any():break
            pair.append((side,entry or (part,doc,attrs,idx,{}),np.flatnonzero(mask),pos[np.unique(idx[mask])].mean(0)))
        if len(pair)==2 and np.max(abs(pair[0][3]*[-1,1,1]-pair[1][3]))<35:
            sides['surfaceglass']=sides['outerglass']
            for side,entry,ids,_ in pair:
                if not entry[4]:changes.append(entry)
                entry[4]['surfaceglass',side]=ids
            inferred['surfaceglass']=sum(len(t[2]) for t in pair)
    (dest.parent/'optics-fit.json').write_text(json.dumps(dict(accepted=accepted,inferred=inferred,skipped=skipped),indent=2))
    accepted.update(inferred)
    if not accepted:return
    import shutil
    shutil.copytree(dest,dest.parent/'before_optics')
    parts=report['parts']
    total=sum(x['triangles'] for x in parts)
    for part,doc,attrs,idx,groups in changes:
        keep=np.ones(len(idx),bool)
        for (label,side),ids in groups.items():
            if label not in accepted:continue
            look=sides[label].format(side)

            require(look in bones,'missing donor lamp '+look)
            path=dest/(part['name']+'_source_'+label+'_'+side+'.glb')
            save(path,doc,attrs,idx[ids])
            parts.append(dict(part,file=str(path),name=path.stem,look=look,
                              on=part.get('on') or ('bodyshell' if look.startswith(('window','windscreen')) else look),triangles=len(ids)))
            keep[ids]=False
        if keep.all():continue
        if keep.any():
            save(Path(part['file']),doc,attrs,idx[keep])
            part['triangles']=int(keep.sum())
        else:parts.remove(part)
    require(total==sum(x['triangles'] for x in parts),'optic split lost triangles')

def bumper_reflectors(report, dest, donor=None):
    """Keep paired narrow bumper inserts out of the emissive tail material."""
    from details import read, save
    # Zorrusso's tail shader also lights passive red inserts during braking.
    # Its wide bumper returns can sit farther below the nearest tail lens.
    wide=donor=='zorrusso'
    pairs=[]
    for side in 'lr':
        name='taillight_'+side
        part=next((p for p in report['parts'] if p['name']==name),None)
        guides=list(dest.glob('*_source_tail_'+side+'.glb'))
        if wide and not guides:guides=list(dest.glob('*_source_outerglass_'+side+'.glb'))
        if not part or not guides:return
        guide=np.vstack([read(f)[1]['POSITION'] for f in guides])*1000
        doc,a,idx=read(part['file'])
        v=a['POSITION']*1000
        # Only consider isolated outboard strips shortly below the actual LED.
        z=guide[:,1].min()
        keep=(v[:,1]<z-90)&(v[:,1]>z-(330 if wide else 240))&(abs(v[:,0])>(300 if wide else 260))&(abs(v[:,0])<900)&(v[:,2]>1800)
        mask=keep[idx].all(1)
        if not mask.any() or mask.all() or np.any(keep[idx].any(1)!=mask):return
        p=v[idx[mask]].reshape(-1,3)
        width,height,depth=np.ptp(p,axis=0)
        if wide:
            if not (120<width<330 and 8<height<53 and width>3.75*height and depth<155):return
        elif not (125<width<330 and 8<height<48 and width>4*height and depth<95):return
        center=(p.min(0)+p.max(0))/2
        allowance=145 if wide else 0
        if not guide[:,0].min()-allowance<center[0]<guide[:,0].max()+allowance:return
        pairs.append((part,doc,a,idx,mask,abs(center)))
    if np.max(abs(pairs[0][-1]-pairs[1][-1]))>20:return
    for part,doc,a,idx,mask,_ in pairs:
        f=dest/('reflector_'+part['name']+'.glb')
        save(f,doc,a,idx[mask])
        save(Path(part['file']),doc,a,idx[~mask])
        part['triangles']=int((~mask).sum())
        report['parts'].append(dict(name=f.stem,file=str(f),finish='plastic',
                                   look='plastic',on='bodyshell',triangles=int(mask.sum())))

def split_stop_strip(report, scene, dest, donor):
    """Bind a verified center stop strip to the donor's independent brake shader."""
    if donor!='zorrusso' or not any(p['name']=='brakelight_m' for p in scene['pieces']):return
    from details import read,save
    from reference_lamps import center_strip
    guide=center_strip(dest,25)
    if guide is None:return
    xyz=guide[:,[0,2,1]]*[1000,1000,-1000]
    halves=[]
    for side in 'lr':
        part=next((p for p in report['parts'] if p['name']=='taillight_'+side),None)
        if not part:return
        doc,a,idx=read(part['file'])
        pos=a['POSITION']*1000
        pad=np.array([38,26,60])
        close=((pos>=xyz.min(0)-pad)&(pos<=xyz.max(0)+pad)).all(1)
        mask=close[idx].all(1)
        if not mask.any() or mask.all() or np.any(close[idx].any(1)!=mask):return
        if np.ptp(pos[idx[mask],0])<.40*np.ptp(xyz[:,0]):return
        halves.append((part,doc,a,idx,mask))
    for part,doc,a,idx,mask in halves:
        path=dest/('stop_'+part['name']+'.glb')
        save(path,doc,a,idx[mask])
        save(Path(part['file']),doc,a,idx[~mask])
        part['triangles']=int((~mask).sum())
        report['parts'].append(dict(part,name=path.stem,file=str(path),look='brakelight_m',
                                    on='bodyshell',triangles=int(mask.sum())))

def round_lens_shells(pos,idx):
    """Recover a three-lens cluster when material splits differ across sides."""
    from covers import groups
    ids=groups(idx,len(pos))
    caps=[]
    for j in np.unique(ids):
        t=pos[idx[ids==j]]
        lo,hi=t.min((0,1)),t.max((0,1))
        w,d,h=hi-lo
        if (45<w<110 and abs(h-w)<4 and d<11 and hi[1]<-1200
                and abs(t[:,:,0].mean())>450 and len(t)>=60):
            caps.append((j,(lo+hi)/2,w))
    # Two small round covers and a larger center with concentric rings.
    if len(caps)!=4:return None
    rings=sorted(caps,key=lambda x:x[2])
    if not (rings[1][2]<60<rings[2][2] and rings[3][2]>85):return None
    if np.linalg.norm((rings[2][1]-rings[3][1])[[0,2]])>5:return None
    centers=np.array([r[1] for r in rings[:3]])
    if np.ptp(centers[:,0])<120 or np.ptp(centers[:,2])<70:return None
    mask=np.zeros(len(idx),bool)
    for j in np.unique(ids):
        t=pos[idx[ids==j]]
        lo,hi=t.min((0,1)),t.max((0,1))
        c=(lo+hi)/2
        w,d,h=hi-lo
        if (w<25 or abs(w-h)>5 or d>60):continue
        if any(np.linalg.norm((c-p)[[0,2]])<6 and -8<c[1]-p[1]<22 for p in centers):
            mask[ids==j]=True
    return mask,centers

