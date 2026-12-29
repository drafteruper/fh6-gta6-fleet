"""Fit named emitter groups to newly classified optical surfaces, in millimetres."""
import json,struct
import numpy as np
from class_manifest import key,LOD
from details import read
from fit import require
from fleet_lights import surfaces

def lampmap(m,n):
 b,o=m.index[key(n)][LOD];rec=m.blocks[b][o:o+176]
 size,t,v=m.array(rec,160,272);cnt=struct.unpack_from('<I',rec,164)[0]
 data=m.blocks[t][v:v+size*272];r={}
 for off in range(0,len(data),272):
  for j in range(16):
   pos=off+16+16*j
   h,_,first,num,f=struct.unpack_from('<IIHHI',data,pos)
   if h and num:
    require(first not in r,'duplicate point range')
    r[first]=('%08x'%h,num,f,pos)
 return r
def jo(s):
 h=0
 for c in s.lower().encode():h=((h+c)*1025)&0xffffffff;h^=h>>6
 h=h*9&0xffffffff; h^=h>>11;return '%08x'%(h*32769&0xffffffff)

roles={jo(x+'_'+y):x+'_'+y for x in 'headlight taillight brakelight drlight headlight_hi foglight reversinglight indicator sidemarker headlightcase'.split() for y in 'l r m m1 m2 lf rf lr rr'.split()}
roles.update({jo(x):x for x in ['platelight','platelight1','interiorlight']})

def sample(v,num,direction):
    # Trace the outer surface within local bands, keeping the curve in depth.
    axis=0 if np.ptp(v[:,0])>=np.ptp(v[:,2]) else 2
    w=v[np.argsort(v[:,axis])]
    out=[]
    for t in (np.arange(num)+.5)/num:
        j=int(t*len(w))
        radius=max(3,int(len(w)/max(10,num)))
        band=w[max(0,j-radius):j+radius+1]
        face=band[direction*band[:,1]>=np.percentile(direction*band[:,1],65)]
        out.append(np.median(face,axis=0))
    result=np.asarray(out)
    result[:,1]-=direction*(55 if num>3 else 32)
    return result/1000

def coupled_drl(folder,counts):
    # Keep the donor function table intact. Without a DRL channel the signature
    # can only illuminate with the low beam. Reject tiny marker bulbs.
    from lens_fit import components
    if any(k and k.startswith('drlight') for k in counts):return False
    if any(counts.get('headlight_'+s)!=1 for s in 'lr'):return False
    centers=[]
    for side in 'lr':
        parts=components(folder,'drl',side)
        if not parts:return False
        t=np.vstack(parts)
        if np.ptp(t[:,:,0])<90 or t[:,:,1].min()<1050:return False
        centers.append(t.mean((0,1)))
    return max(abs(centers[0]*[-1,1,1]-centers[1]))<24


# Keep the established optical paths on fleets with a confirmed visible lens.
# New imports default to the exterior clearance pass.
_CALIBRATED = set('avent bmw_i8 porsche_992 corv_c8 ferrari_488p wrx_sti lt765 nevera valk sesto r8'.split())
_BLOOM = set('mc12 jesko revuelto civic_fk8'.split())


# Calibration in millimetres relative to the assembled outer surface.
# Slight recess limits flare while preserving the curved lens outline.
_RECESS = dict(rs6_avant=1, ferrari_f8=1, mclaren_p1=1, r34_v=2, contgt=2,
               eclips=2, gtr_r35=7, jesko=12, mc12=12, revuelto=11)
_BEAM_RECESS = dict(mustang_gt=58, enzo=32, ferrari_f8=52, supra_mk4=43,
                    gtb296=38,lt765=35,mc20=27,amg_one=28,elise=32,jesko=30,nsx_type_s=25,contgt=36,gr86=14,
                    gtr97=70, agera=36,cam_zl1=34, amg_gt=8, viper_acr=7, zr1=7)

def clear_lenses(folder, points, rows):
    # Trace against the assembled body, including moving panels in closed pose.
    # The source optical cover alone omits trim and the outer body shell.
    from lighting import depth
    n=folder.parent.name
    if n in _CALIBRATED and n not in ('lt765','valk','sesto'):return
    groups={roles.get(h):points[i:i+k,:3] for i,(h,k,*_) in rows.items()}
    ends={}
    def surface(d):
        if d not in ends:
            mesh=[]
            for path in sorted(folder.glob('*.glb')):
                if '_source_' in path.name or path.name.startswith(('steer','bay_','door_')):continue
                _,a,idx=read(path)
                v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
                t=v[idx]
                t=t[(d*t[:,:,1].mean(1)>950)&(abs(t[:,:,0].mean(1))>120)]
                if len(t):mesh.append(t)
            if not mesh:return None
            t=np.vstack(mesh)
            ends[d]=t,t.min(1),t.max(1)
        return ends[d]
    def project(arr,d,margin):
        shell=surface(d)
        if shell is None:return
        t,lo,hi=shell
        for pt in arr:
            x,y,z=pt*1000
            hits=(lo[:,0]<=x)&(hi[:,0]>=x)&(lo[:,2]<=z)&(hi[:,2]>=z)
            edge=depth(t[hits],x,z,d)
            # Reject unrelated geometry such as a wing or splitter.
            if np.isfinite(edge) and -24<d*(edge-y)<115:
                y=edge
            pt[1]=(y+d*margin)/1000
    for side in 'lr':
        tail=groups.get('taillight_'+side)
        brake=groups.get('brakelight_'+side)
        if tail is not None:
            recess=_RECESS.get(n,9 if n in _BLOOM else 4.5)
            # Thin covered strips need more clearance on the wraparound returns.
            if n in ('rs6_avant','mclaren_p1','ferrari_f8','contgt','eclips','r34_v'):
                recess=-46.0 if n in ('mclaren_p1','eclips') else -8.0
            project(tail,-1,-recess)
            # Do not bias left vs right in vehicle space. The camera and the
            # vehicle need not face the same way. Both sides use equal depth.
            if n in ('mclaren_p1','ferrari_f8','rs6_avant','r34_v'):
                tail[:,1]-=.019 if n in ('ferrari_f8','mclaren_p1') else .006
            if n in ('valk','sesto','wrx_sti','viper_acr'):project(tail,-1,12. if n in ('valk','sesto') else 5.)
            if brake is not None and n in ('mc12','revuelto','jesko'):
                project(brake,-1,-28.)
            if brake is not None and n in ('gtr_r35','evo8_mr','nsx_type_s','eclips','rs6_avant','mclaren_p1','ferrari_f8','r34_v','contgt'):
                project(brake,-1,8.)
            if brake is not None and len(brake) in (24,36) and len(tail)>=len(brake):
                # Sample actual running-light contours, without bridging separate rings.
                ix=((np.arange(len(brake))+.5)*len(tail)/len(brake)).astype(int)
                brake[:]=tail[ix]
                # A brake contour should remain visible even on recessed running lights.
                brake[:,1]+=(-.006 if len(brake)==36 else -.0015 if n=='civic_fk8' else .001)
                if len(brake)==36:
                    # Keep the second row off the running contour, inside the same lens.
                    brake[:,2]+=.004
        for role in ('headlight_','headlight_hi_'):
            a=groups.get(role+side)
            if a is None:continue
            if n in _BEAM_RECESS or (n=='civic_fk8' and role=='headlight_hi_'):
                # Separate projector and trim. Do not bury the shared DRL strip.
                bulb=a[:1] if len(a)==33 else a
                extra=28 if n in ('lt765','mustang_gt','amg_one','nsx_type_s','ferrari_f8','supra_mk4','jesko','cam_zl1') or (role=='headlight_hi_' and n in ('mc20','civic_fk8','contgt')) else 0
                if n in ('amg_one','nsx_type_s','mustang_gt','ferrari_f8') or (role=='headlight_hi_' and n in ('civic_fk8','gtr97','contgt','mc20')):
                    extra+=55
                project(bulb,1,-_BEAM_RECESS.get(n,12)-extra)
                if len(a)==33:project(a[1:],1,-4)
            elif (folder/('popup_'+side+'.glb')).exists():
                # Project the auxiliary low-beam source onto the raised pod.
                a[:,1]+=.018
            elif n in ('agera','m3_e46','mc12') or not any(folder.glob('*_source_head_'+side+'.glb')):
                project(a,1,4)
    for side in 'lr':
        if n in ('wrx_sti','viper_acr','miata') and 'headlight_'+side in groups:
            project(groups['headlight_'+side],1,15. if n=='wrx_sti' else 8.)

    # Duplicate donor projector points can occupy exactly the same optical path.
    for mid in ('headlight_m','headlight_m1'):
        extra=groups.get(mid)
        if extra is None:continue
        # Donor suffixes are not consistently left-to-right.
        side='l' if extra[0,0]<0 else 'r'
        main=groups.get('headlight_'+side)
        if extra is not None and main is not None and n not in ('countach','miata','rx7','f40'):
            if np.linalg.norm(extra[0]-main[0])<.05: extra[:,1]-=.070
    # Dense center arrays belong to the donor, keep them behind blank trim.
    if n=='gtr97':
        for key in ('headlight_m','headlight_m1'):
            if key in groups:groups[key][:,1]-=.085
    if n in _BLOOM:
        for key in ('taillight_m','taillight_m1','brakelight_m','brakelight_m1','brakelight_m2'):
            if key in groups:groups[key][:,1]+=.100



def refit(cls,n,pts,work,diagnostics=None):
    from lens_fit import fit
    cache={}
    folder=work/'detail'
    rows=lampmap(cls,n)
    covered=np.zeros(len(pts),int)
    sources={}
    audit=[]
    def cloud(role,side,front):
        d=1 if front else -1
        sign=-1 if side=='l' else 1
        for label in dict.fromkeys([role,'head' if front else 'tail','frontglass' if front else 'outerglass','projector' if front else 'surfaceglass']):
            arrays=[]
            for f in sorted(folder.glob('*_source_'+label+'_'+side+'.glb')):
                _,a,i=read(f)
                v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
                arrays.append(v[i].mean(1))
            if arrays:
                v=np.vstack(arrays)
                v=v[(v[:,1]*d>1050)&(v[:,0]*sign>230)]
                if len(v):return v,label
        _,v,i,_,_=surfaces(folder,front,sign)[0]
        return v[i].mean(1),'geometry'
    coupled=(
        all(any(roles.get(h)=='headlight_'+s and num==33 for h,num,*_ in rows.values()) for s in 'lr')
        and coupled_drl(folder,dict.fromkeys((roles.get(x[0]) for x in rows.values()),1)))
    for first,(h,count,*_) in rows.items():
        require(first+count<=len(pts),'range overflow')
        covered[first:first+count]+=1
        name=roles.get(h,'')
        if not name or name.startswith(('plate','interior')):continue
        kind,side=name.rsplit('_',1)
        front=kind.startswith(('head','dr','fog')) or side.endswith('f')
        if side.startswith('m'):
            # A donor center strip without a corresponding center guide must stay hidden.
            if kind=='brakelight' and abs(pts[first:first+count,0].mean())<.2:
                panels=[]
                for path in folder.glob('*glass.glb'):
                    _,a,_=read(path)
                    v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
                    panels.append(v[(abs(v[:,0])<300)&(v[:,1]<-800)&(v[:,2]>350)])
                if panels and sum(map(len,panels)):
                    glass=np.vstack(panels)
                    edge=glass[glass[:,2]>=glass[:,2].max()-30]
                    pts[first:first+count,:3]=[0,(np.median(edge[:,1])+30)/1000,(np.median(edge[:,2])-30)/1000]
                    pts[first:first+count,0]=np.linspace(-.085,.085,count) if count>1 else 0
                    audit.append([name,count,'rear window'])
                    continue
            if kind=='taillight' and count>2 and abs(pts[first:first+count,0].mean())<.2:
                pts[first:first+count,1]*=.72
                audit.append([name,count,'inset center'])
                continue
            side='l' if pts[first:first+count,0].mean()<0 else 'r'
        role={'headlight':'head','headlight_hi':'high','drlight':'drl','brakelight':'brake',
              'taillight':'tail','reversinglight':'reverse'}.get(kind,kind)
        k=role,side[0],front
        if k not in sources:sources[k]=cloud(*k)
        v,label=sources[k]
        if name.startswith(('taillight_m','brakelight_m')):
            kind='inner_'+kind
            role=kind
        xyz,info=fit(folder,role,kind,side[0],count,front,cache,sample(v,count,1 if front else -1),label)
        if kind=='headlight' and count==33 and name in ('headlight_l','headlight_r') and coupled:
            bulb,bi=fit(folder,role,kind,side[0],1,True,cache,xyz[:1],label)
            line,li=fit(folder,'drl','drlight',side[0],32,True,cache,xyz[1:],'drl')
            xyz=np.vstack([bulb,line])
            info=dict(li,method='low beam + source DRL',reason='shared switch')
            for field in ('verified','paths','oblique','refitted','emitter','unresolved'):
                info[field]=bi.get(field,0)+li.get(field,0)
            info['unique']=len(np.unique(xyz.round(5),axis=0))
        require(xyz.shape==(count,3) and np.isfinite(xyz).all(),'invalid fitted path')
        pts[first:first+count,:3]=xyz
        label=info['method']
        if diagnostics is not None:diagnostics.append(dict(model=n,lamp=name,count=count,**info))
        audit.append([name,count,label])
    clear_lenses(folder,pts,rows)
    from reference_lamps import apply
    adjusted=apply(folder,{roles[h]:pts[i:i+k,:3] for i,(h,k,*_) in rows.items() if h in roles})
    # Set final optical depth after reference guides, which can replace the
    # earlier surface fit. Independent highs never move the running strip.
    from optical_profile import fit_optics
    fit_optics(n,{roles[h]:pts[i:i+k,:3] for i,(h,k,*_) in rows.items() if h in roles})
    # Mirror the winding of opposite lens returns and sample across
    # the height of thin strips instead of stacking an entire row at mid-height.
    for i,(h,count,*_) in rows.items():
        role=roles.get(h,'')
        if n in ('ferrari_f8','eclips','contgt') and role in ('taillight_l','taillight_r'):
            cloud=pts[i:i+count,:3]
            cloud[:,2]+=np.resize([-.003,0,.003],count)
            if n!='ferrari_f8' and role.endswith('_l'):cloud[:]=cloud[::-1].copy()
        if n=='contgt' and role in ('brakelight_l','brakelight_r'):
            cloud=pts[i:i+count,:3]
            cloud[:,1]-=.009
            cloud[:,2]+=np.resize([-.004,.004],count)
    for row in audit:
        if row[0] in adjusted:row[2]='reference contour'
    if diagnostics is not None:
        for entry in diagnostics:
            if entry['model']==n and entry['lamp'] in adjusted:
                entry.update(method='reference contour',review='verify in game',reason='reference fit after initial lens audit')
    require((covered==1).all() and np.isfinite(pts).all() and audit,'invalid lamp map '+n)
    return 'fresh '+json.dumps(audit,separators=(',',':'))

def normalize(cls,name,original,folder=None):
    """Balance paired running lights in private copies of the two arrays."""
    from class_manifest import ref
    rows=lampmap(cls,name)
    counts={roles.get(h):num for h,num,flag,_ in rows.values()}
    wanted={}
    for left,right,minimum in [('taillight_l','taillight_r',42),('drlight_lf','drlight_rf',32)]:
        if left=='taillight_l' and folder:
            from lens_fit import components
            if all(any(np.ptp(t[:,:,2])>180 for t in components(folder,'outerglass',s)) and
                   sum(np.ptp(t[:,:,0])>150 and t[:,:,2].min()>0 for t in components(folder,'outerglass',s))==2 for s in 'lr'):
                minimum=96
        if left=='taillight_l' and name in ('rs6_avant','valk','ferrari_f8'):
            minimum=max(minimum,72)
        if left in counts and right in counts:
            target=max(minimum,round((counts[left]+counts[right])/2))
            wanted[left]=wanted[right]=target
    if name not in _CALIBRATED:
        for side in 'lr':
            tail='taillight_'+side
            brake='brakelight_'+side
            if tail in wanted and name in _BLOOM:wanted[tail]=min(64,wanted[tail])
            if tail in wanted and brake in counts and (counts[brake] in (1,5) or (counts[brake]>=48 and 'brakelight_m2' in counts)):
                wanted[brake]=min(36 if name in ('gtr_r35','nsx_type_s','eclips','evo8_mr','s15_r') else 24,wanted[tail])
    if name=='ferrari_488p' and folder:
        from reference_lamps import led_faces,center_strip
        if all(len(led_faces(folder,s))==12 for s in 'lr'):
            for s in 'lr':wanted['drlight_'+s+'f']=12
        if center_strip(folder,16) is not None:
            for s in 'lr':wanted['brakelight_'+s]=26
    if name=='ferrari_f8':
        for side in 'lr':wanted['taillight_'+side]=64
    if name=='supra_gr':
        for side in 'lr':wanted['taillight_'+side]=72
    if name=='supra_mk4':
        for s in 'lr':wanted['brakelight_'+s]=40
    if name in ('nsx_type_s','revuelto'):
        for side in 'lr':
            if 'taillight_'+side in wanted:wanted['taillight_'+side]=112 if name=='nsx_type_s' else 80
    if folder and 3<=counts.get('brakelight_m',0)<24:
        from reference_lamps import center_strip
        guide=center_strip(folder,24)
        if guide is not None:wanted['brakelight_m']=max(24,min(96,round(np.ptp(guide[:,0])*100)))
    if folder and (coupled_drl(folder,counts) or (name in ('gr86','nsx_type_s','supra_gr','rs6_avant') and all(counts.get('headlight_'+s)==1 for s in 'lr'))):
        for side in 'lr':wanted['headlight_'+side]=33
    if name=='ferrari_f8' and folder:
        from lens_fit import components
        if all(len(components(folder,'head',side))==3 for side in 'lr'):
            for side in 'lr':wanted['headlight_'+side]=12
    articulated=folder and all((folder/('popup_'+side+'.glb')).is_file() and
                                counts.get('headlight_'+side)==1 for side in 'lr')
    if articulated:
        for side in 'lr':wanted['headlight_'+side]=127
    if name in ('mc12','nevera','revuelto') and wanted.get('brakelight_m',counts.get('brakelight_m',0))>=24:
        wanted['brakelight_m']=18
    if name in _CALIBRATED and name not in ('valk','sesto') and not any(wanted.get(roles.get(h),num)!=num for h,num,_,_ in rows.values()):return original.copy()
    b,o=cls.index[key(name)][LOD]
    rec=cls.blocks[b]
    size,t,pos=cls.array(rec,o+160,272)
    _,u,_=cls.array(rec,o+112,16)
    require(cls.types[t]==257 and len({t,u,b})==3,'incompatible private map')
    data=cls.blocks[t][pos:pos+size*272]
    out=[]
    for start,(h,num,flag,off) in sorted(rows.items()):
        length=wanted.get(roles.get(h),num)
        first=len(out)
        if length==num:out.extend(original[start:start+num])
        else:
            require(flag in (0,0x40000),'unexpected lamp flags')
            chunk=original[start+np.arange(length)*num//length].copy()
            chunk[:,3]=(np.arange(length)+.5)/length
            out.extend(chunk)
            if not roles.get(h,'').startswith('brakelight_'):
                flag=0x40000
        # Use the discrete emitter mode on independent running contours.
        if (name not in _CALIBRATED or name in ('valk','sesto')) and (roles.get(h) in ('taillight_l','taillight_r') or (roles.get(h) in ('brakelight_l','brakelight_r') and length in (24,36) and num>=48)):
            flag=0
        if name=='contgt' and roles.get(h) in ('taillight_l','taillight_r','brakelight_l','brakelight_r'):
            flag=0
        if articulated and roles.get(h) in ('headlight_l','headlight_r'):flag=0
        # Physically separate brake clusters must not be joined across bodywork.
        if name=='ferrari_f8' and roles.get(h) in ('headlight_l','headlight_r'):flag=0
        if name=='ferrari_488p' and roles.get(h) in ('drlight_lf','drlight_rf'):flag=0
        if name in ('supra_mk4','ferrari_f8','rx7','nsx_type_s','amg_one','ferrari_488p') and roles.get(h) in ('brakelight_l','brakelight_r') and flag==0x40000:
            flag=0
        struct.pack_into('<HHI',data,off+8,first,length,flag)
    result=np.asarray(out,dtype='<f4')
    require(len(result)<65536,'oversized point buffer')
    rec[o+112:o+128]=struct.pack('<II',len(result),len(result))+ref(u,cls.append(u,result.tobytes(),16))
    rec[o+168:o+176]=ref(t,cls.append(t,data,16))
    return result

