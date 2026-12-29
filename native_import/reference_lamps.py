"""Resample reference patterns on the installed lens, using normalized lens coordinates."""
import numpy as np
from lens_fit import components, depth
from details import read

def section(mesh, x):
    # Intersect each triangle edge with a vertical plane. Curved strips cannot
    # be sampled accurately by interpolating the bounding box in depth.
    a=mesh.reshape(-1,3)
    b=np.roll(mesh,1,axis=1).reshape(-1,3)
    cut=(a[:,0]<x)!=(b[:,0]<x)
    a,b=a[cut],b[cut]
    if not len(a):return None
    p=a+(b-a)*((x-a[:,0])/(b[:,0]-a[:,0]))[:,None]
    return p

def path(mesh,uv,d=-1,offset=3):
    x0=abs(mesh[:,:,0]).min()
    width=np.ptp(abs(mesh[:,:,0]))
    sign=np.sign(mesh[:,:,0].mean())
    out=[]
    for u,v in uv:
        x=sign*(x0+u*width)
        cut=section(mesh,x)
        if cut is None:return None
        z=cut[:,2].min()+v*np.ptp(cut[:,2])
        y=depth(mesh,x,z,d)
        if not np.isfinite(y):
            y=cut[np.argmin(abs(cut[:,2]-z)),1]
        out.append([x,y+d*offset,z])
    return np.array(out)/1000

def sweep(nodes,k):
    a=np.array(nodes)
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
    return np.column_stack([np.interp(np.linspace(0,t[-1],k),t,c) for c in a.T])

def apply(folder,groups):
    n=folder.parent.name
    changes={}
    def setpath(key,arr):
        if arr is None or key not in groups:return
        old=groups[key]
        if arr.shape!=old.shape or not np.isfinite(arr).all():raise ValueError(key)
        old[:]=arr
        changes[key]=len(arr)
    if 'brakelight_m' in groups:
        setpath('brakelight_m',center_strip(folder,len(groups['brakelight_m'])))
    if n=='rs6_avant':
        for side in 'lr':
            # Continue across the tailgate seam without projecting on the paint.
            outer=max(components(folder,'outerglass',side),key=lambda t:np.ptp(t[:,:,0]))
            inner=max(components(folder,'lidglass',side),key=lambda t:np.ptp(t[:,:,0]))
            key='taillight_'+side
            count=len(groups[key])
            a=path(inner,sweep([(.045,.42),(.76,.34),(.982,.36)],count//2),offset=9)
            b=path(outer,sweep([(.025,.43),(.72,.41),(.9,.55),(.92,.68)],count-count//2),offset=9)
            if a is not None and b is not None:
                setpath(key,np.vstack([a,b]))
                key='brakelight_'+side
                setpath(key,path(outer,sweep([(.055,.48),(.78,.47),(.92,.64)],len(groups[key])),offset=8))
            # The twelve brow modules are classified as headlamps in this mesh.
            head=components(folder,'head',side)
            key='headlight_'+side
            if len(head)==12 and len(groups[key])==33:
                cells=sorted([a.mean((0,1)) for a in head],key=lambda pt:abs(pt[0]))
                glass=max(components(folder,'frontglass',side),key=lambda t:np.ptp(t[:,:,0]))
                guide=[]
                for c,chunk in zip(cells,np.array_split(np.arange(32),12)):
                    for z in np.linspace(c[2]-5,c[2]+5,len(chunk)):
                        y=depth(glass,c[0],z,1)
                        guide.append([c[0],y-4 if np.isfinite(y) else c[1],z])
                setpath(key,np.vstack([groups[key][:1],np.array(guide)/1000]))
        return changes
    if n=='valk':
        for side in 'lr':
            cells=[t for t in components(folder,'outerglass',side) if np.ptp(t[:,:,2])>=8]
            if len(cells)!=3:continue
            key='taillight_'+side
            dots=[]
            for cell in sorted(cells,key=lambda t:abs(t[:,:,0].mean())):
                for sign in (-1,1):
                    row=path(cell,[(x,.5) for x in np.linspace(.05,.95,12)],offset=10)
                    if row is not None:
                        row[:,2]+=sign*.009
                        dots.extend(row)
            if len(dots)==len(groups[key]):setpath(key,np.array(dots))
        return changes
    if n=='supra_gr':
        for side in 'lr':
            faces=[t.mean((0,1)) for t in components(folder,'head',side)
                   if np.ptp(t[:,:,0])>55 and np.ptp(t[:,:,1])<1 and np.ptp(t[:,:,2])>38]
            key='headlight_'+side
            if len(faces)==3 and len(groups.get(key,()))==33:
                glass=max(components(folder,'frontglass',side),key=lambda t:np.ptp(t[:,:,0]))
                guide=path(glass,sweep([(.055,.12),(.5,.09),(.82,.16),(.9,.35),(.92,.84)],30),1,-3)
                bulbs=[]
                for x,y,z in sorted(faces,key=lambda c:abs(c[0])):
                    edge=depth(glass,x,z,1)
                    bulbs.append([x,edge-9 if np.isfinite(edge) else y+5,z])
                if guide is not None:setpath(key,np.vstack([np.array(bulbs)/1000,guide]))
            cover=max(components(folder,'outerglass',side),key=lambda t:np.ptp(t[:,:,0]))
            for role in ('taillight_','brakelight_'):
                key=role+side
                k=len(groups[key])
                line=k//4 if role=='taillight_' else 0
                uv=sweep([(.45,.52),(.62,.77),(.82,.78),(.91,.51),(.88,.32),(.62,.24),(.52,.32),(.45,.52)],k-line+1)[:-1]
                if line:uv=np.vstack([sweep([(.03,.52),(.424,.52)],line),uv])
                setpath(key,path(cover,uv))
        return changes
    if n=='ferrari_488p':
        strip=center_strip(folder,16)
        for side in 'lr':
            dots=led_faces(folder,side)
            key='drlight_'+side+'f'
            if len(dots)==len(groups.get(key,()))==12:setpath(key,dots)
            if strip is not None:
                key='brakelight_'+side
                if len(groups.get(key,()))==26:
                    ring=groups['taillight_'+side]
                    angle=np.arange(18)*np.pi/9
                    pts=np.tile((ring.min(0)+ring.max(0))/2,(18,1))
                    pts[:,0]+=np.ptp(ring[:,0])*.49*np.cos(angle)
                    pts[:,2]+=np.ptp(ring[:,2])*.49*np.sin(angle)
                    pts[:,1]+=.001
                    if len(ring)==52:
                        # Follow the brake ring with even angular spacing and
                        # avoid duplicating the seam at the outer edge.
                        t=np.arange(len(ring))*(2*np.pi/len(ring))
                        center=(ring.min(0)+ring.max(0))/2
                        rim=np.tile(center,(len(t),1))
                        rim[:,0]+=np.ptp(ring[:,0])*.49*np.cos(t)*(-1 if side=='l' else 1)
                        rim[:,2]+=np.ptp(ring[:,2])*.49*np.sin(t)
                        setpath('taillight_'+side,rim)
                    setpath(key,np.vstack([pts,strip[:8] if side=='l' else strip[8:]]))
        return changes
    if n=='evo8_mr':
        for side in 'lr':
            sign=-1 if side=='l' else 1
            glass=max(components(folder,'outerglass',side),key=lambda t:np.ptp(t[:,:,0]))
            lo=abs(glass[:,:,0]).min()
            w=np.ptp(abs(glass[:,:,0]))
            for key in ['taillight_'+side,'brakelight_'+side]:
                uv=[]
                for j,chunk in enumerate(np.array_split(groups[key],2)):
                    i=np.arange(len(chunk))
                    r=np.sqrt((i+.5)/len(i))*(39 if j==0 else 36)
                    for x,z in zip((617 if j==0 else 714)+r*np.cos(i*2.4),453+r*np.sin(i*2.4)):
                        c=section(glass,sign*x)
                        if c is None:break
                        uv.append(((x-lo)/w,np.clip((z-c[:,2].min())/max(1,np.ptp(c[:,2])),.03,.97)))
                if len(uv)==len(groups[key]):setpath(key,path(glass,uv))
            # Reuse the existing bulbs at each end of the headlamp assembly.
            front=max(components(folder,'frontglass',side),key=lambda t:np.ptp(t[:,:,0]))
            key='headlight_'+side
            if len(groups.get(key,()))==4:
                setpath(key,path(front,[(.178,.45),(.195,.45),(.724,.58),(.741,.58)],1,-6))
            for key in ['drlight_'+side+'f','taillight_m' if side=='l' else 'taillight_m1','brakelight_m' if side=='l' else 'brakelight_m2']:
                if key in groups:
                    groups[key][:,1]+=(-.08 if key.startswith('dr') else .08)
        return changes
    if n=='elise':
        # Inner circular running/brake lenses. The outer pair is unlit.
        for side in 'lr':
            circles=[t for t in components(folder,'outerglass',side) if 80<np.ptp(t[:,:,0])<120 and 80<np.ptp(t[:,:,2])<120]
            if not circles:continue
            inner=min(abs(t[:,:,0]).mean() for t in circles)
            lens=np.vstack([t for t in circles if abs(t[:,:,0]).mean()<inner+20])
            for prefix in ('taillight_', 'brakelight_'):
                key=prefix+side
                i=np.arange(len(groups.get(key,())))
                if len(i):
                    r=.422*np.sqrt((i+.5)/len(i))
                    setpath(key,path(lens,np.column_stack([.5+r*np.cos(i*2.4),.5+r*np.sin(i*2.4)])))
            lens=components(folder,'frontglass',side)
            if lens and len(groups.get('headlight_'+side,()))==1:
                center=path(max(lens,key=lambda t:np.ptp(t[:,:,0])),[(.5,.5)],1,1)
                for key in ('headlight_'+side,'headlight_hi_'+side):
                    if len(groups.get(key,()))==1:setpath(key,center)
        key='brakelight_m'
        if key in changes:
            strip=groups[key].copy()
            x=np.concatenate([np.linspace(j+.10,j+.90,len(chunk)) for j,chunk in enumerate(np.array_split(strip,5))])/5
            setpath(key,np.column_stack([np.interp(x,np.linspace(0,1,len(strip)),v) for v in strip.T]))
        return changes
    if n not in ('amg_one','gr86','rx7','miata','nsx_type_s','revuelto','ferrari_f8','supra_mk4','viper_acr'):return changes
    # Split the high-mounted strip between discrete brake arrays only where
    # the donor has no dedicated function and a separate center mesh exists.
    if n in ('rx7','nsx_type_s','ferrari_f8','supra_mk4') and 'brakelight_m' not in groups:
        strip=center_strip(folder,32)
        if strip is not None:
            for s,half in zip('lr',np.split(strip,2)):
                key='brakelight_'+s
                if len(groups.get(key,()))>=24:
                    tail=groups['taillight_'+s]
                    # Sort by outward distance so mirrored donor paths with opposite
                    # winding retain the same distribution on both sides.
                    ordered=tail[np.lexsort((tail[:,2],abs(tail[:,0]).round(4)))]
                    sidepoints=ordered[np.linspace(0,len(tail)-1,len(groups[key])-16,dtype=int)]
                    if n=='supra_mk4':
                        # Retain both circular brake clusters in their original order.
                        sidepoints=groups[key][:len(groups[key])-16]
                    setpath(key,np.vstack([sidepoints,half]))
    if n=='supra_mk4':
        # Four physical cups, but only the middle two carry the red lamps.
        from covers import groups as connected
        for side in 'lr':
            _,a,i=read(folder/('taillight_'+side+'.glb'))
            v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
            ids=connected(i,len(v))
            cups=[]
            for j in np.unique(ids):
                t=v[i[ids==j]].reshape(-1,3)
                w,d,h=np.ptp(t,axis=0)
                c=(t.min(0)+t.max(0))/2
                if 75<w<110 and 75<h<110 and d<50 and c[2]>100 and all(abs(c[0]-other[0])>35 for other in cups):
                    cups.append(c)
            if len(cups)!=4:continue
            cups.sort(key=lambda c:abs(c[0]))
            mesh=max(components(folder,'outerglass',side),key=lambda a:np.ptp(a[:,:,0]))
            for role,k in [('taillight_',42),('brakelight_',24)]:
                key=role+side
                if len(groups[key])<k:continue
                pts=[]
                for c in cups[1:3]:
                    for i in range(k//2):
                        r=35*np.sqrt((i+.5)/(k//2))
                        x=c[0]+np.sign(c[0])*r*np.cos(i*2.4)
                        z=c[2]+r*np.sin(i*2.4)
                        y=depth(mesh,x,z,-1)
                        if np.isfinite(y):pts.append([x,y-4,z])
                if len(pts)==k:setpath(key,np.vstack([np.array(pts)/1000,groups[key][k:]]))
    if n=='ferrari_f8':
        # Use the optical faces. The front glass label on this mesh points
        # at a narrow reflector on the bumper rather than the projectors.
        for side in 'lr':
            cells=sorted(components(folder,'head',side),key=lambda t:abs(t[:,:,0]).mean())
            key='headlight_'+side
            if len(cells)==3 and len(groups.get(key,()))==12:
                samples=[path(t,[(x,.52) for x in (.18,.38,.62,.82)],1,-4) for t in cells]
                if all(a is not None for a in samples):
                    setpath(key,np.vstack(samples))
                    hi='headlight_hi_'+side
                    if len(groups.get(hi,()))==1:
                        setpath(hi,samples[-1][1:2]-[0,.028,0])
            strips=sorted(components(folder,'tail',side),key=lambda t:abs(t[:,:,0]).mean())
            glass=components(folder,'outerglass',side)
            if len(strips)!=2 or not glass:continue
            cover=np.vstack(glass)
            key='taillight_'+side
            runs=[path(t,[(x,.5) for x in np.linspace(.03,.97,len(a))]) for t,a in zip(strips,np.array_split(groups[key],2))]
            if any(a is None for a in runs):continue
            tail=np.vstack(runs)
            for pt in tail:
                y=depth(cover,pt[0]*1000,pt[2]*1000,-1)
                if np.isfinite(y) and abs(y-pt[1]*1000)<125:pt[1]=(y-4)/1000
            setpath(key,tail)
            brake='brakelight_'+side
            if brake in changes and len(groups[brake])==24:
                # Preserve the independently fitted center brake strip.
                setpath(brake,np.vstack([tail[((np.arange(8)+.5)*len(tail)/8).astype(int)],groups[brake][-16:]]))
        return changes
    if n=='supra_mk4':return changes
    for s in 'lr':
        if n=='nsx_type_s':
            _,a,idx=read(folder/('taillight_'+s+'.glb'))
            t=(a['POSITION'][:,[0,2,1]]*[1000,-1000,1000])[idx]
            t=t[(t[:,:,2].min(1)>0)&(t[:,:,2].max(1)<235)&(abs(t[:,:,0]).max(1)<850)]
            if len(t):
                key='taillight_'+s
                k=len(groups[key])
                # Upper line crosses the trunk seam, the lower return stops short.
                line=[]
                for x,zoff in list(zip(np.linspace(3,757,round(k*.66)),[0]*round(k*.66)))+list(zip(np.linspace(756,420,k-round(k*.66)),[1]*(k-round(k*.66)))):
                    x*=(-1 if s=='l' else 1)
                    c=section(t,x)
                    if c is None:break
                    z=c[:,2].min()+4 if zoff else c[:,2].max()-8
                    y=depth(t,x,z,-1)
                    if not np.isfinite(y):y=c[np.argmin(abs(c[:,2]-z)),1]
                    line.append([x,y-5,z])
                if len(line)==k:
                    setpath(key,np.array(line)/1000)
                    brake='brakelight_'+s
                    if brake in changes:
                        groups[brake][:-16]=groups[key][np.linspace(round(.37*k),k-1,len(groups[brake])-16,dtype=int)]
                if len(groups.get('reversinglight_'+s,()))==1:
                    setpath('reversinglight_'+s,path(t,[(465/abs(t[:,:,0]).max(),.54)]))
        if n in ('nsx_type_s','gr86'):
            key='headlight_'+s
            glass=components(folder,'frontglass',s)
            if glass and len(groups.get(key,()))==33:
                nodes=[(.09,.12),(.59,.09),(.81,.16),(.88,.38),(.89,.92)] if n=='gr86' else [(.03,.1),(.7,.1),(.94,.23)]
                guide=path(max(glass,key=lambda t:np.ptp(t[:,:,0])),sweep(nodes,32),1,-3)
                if guide is not None:
                    bulb=groups[key][0].copy()
                    if n=='gr86':
                        x,y,z=components(folder,'head',s)[0].mean((0,1))
                        edge=depth(max(glass,key=lambda t:np.ptp(t[:,:,0])),x,z,1)
                        if np.isfinite(edge):bulb=np.array([x,edge-14,z])/1000
                    setpath(key,np.vstack([bulb,guide]))
        if n=='rx7' and len(groups.get('reversinglight_'+s,()))==1:
            _,a,idx=read(folder/('taillight_'+s+'.glb'))
            t=(a['POSITION'][:,[0,2,1]]*[1000,-1000,1000])[idx]
            t=t[(t[:,:,2].max(1)<0)&(t[:,:,1].max(1)<-2100)&(abs(t[:,:,0]).min(1)>400)&(abs(t[:,:,0]).max(1)<540)]
            if len(t):setpath('reversinglight_'+s,path(t,[(.5,.5)]))
        covers=components(folder,'outerglass',s)
        if not covers:continue
        cover=max(covers,key=lambda t:np.ptp(t[:,:,0]))
        for role in ('taillight_','brakelight_'):
            key=role+s
            k=len(groups.get(key,()))
            if k<6:continue
            if n=='viper_acr':
                panels=[t for t in covers if np.ptp(t[:,:,2])>90 and np.ptp(t[:,:,0])>120]
                if len(panels)!=2:continue
                cover=np.vstack(panels)
                uv=sweep([(.07,.57),(.18,.79),(.81,.83),(.93,.71),(.9,.44),(.76,.21),(.26,.15),(.07,.57)],k+1)[:-1]
            elif n=='revuelto':
                # Independent branches avoid a diagonal shortcut between tips.
                fork=(.73,.31)
                first=round(.54*k)
                second=round(.3*k)
                uv=np.vstack([sweep([(.045,.34),fork],first),sweep([fork,(.91,.92)],second+1)[1:],sweep([fork,(.975,.14)],k-first-second+1)[1:]])
            elif n=='amg_one':
                # Three separate banks, with a dark interval between banks.
                uv=[]
                for j,chunk in enumerate(np.array_split(np.arange(k),3)):
                    for i,t in enumerate(np.linspace(0,1,len(chunk))):
                        u=.18+.215*j+.158*t
                        uv.append((u,.36+.19*u+(.052 if i%2 else -.052)))
            elif n=='gr86':
                uv=sweep([(.16,.85),(.68,.88),(.86,.85),(.85,.53),(.75,.27),(.55,.14),(.04,.09)],k)
            elif n=='miata':
                uv=[]
                for i,t in enumerate(np.linspace(-1,1,k)):
                    uv.append((.48+((i%3)-1)*(.06+.047*t*t),.5+.395*t))
            else:
                uv=[]
                for j,chunk in enumerate(np.array_split(np.arange(k),2)):
                    for i,t in enumerate(np.linspace(0,1,len(chunk))):
                        uv.append((.055+.285*j+.265*t,.51+.21*((i%3)-1)))
            fitted=path(cover,uv,offset=5 if role=='brakelight_' else 3)
            if n=='rx7' and role=='brakelight_' and fitted is not None and k>=24:
                fitted=np.vstack([fitted[np.linspace(0,k-1,k-16,dtype=int)],groups[key][-16:]])
            setpath(key,fitted)
        if n=='miata':
            roundels=[t for t in covers if 80<np.ptp(t[:,:,0])<120 and 80<np.ptp(t[:,:,2])<120]
            if roundels and len(groups.get('reversinglight_'+s,()))==1:
                setpath('reversinglight_'+s,path(min(roundels,key=lambda t:abs(t[:,:,0].mean())),[(.5,.5)]))
        if n=='amg_one':
            # Two outboard projector modules per side with paired shell layers.
            key='headlight_'+s
            cells=sorted(components(folder,'head',s),key=lambda t:abs(t[:,:,0]).mean())
            if len(cells)==6 and len(groups.get(key,()))==15:
                lamps=[]
                for layer,portion in zip((cells[2:4],cells[4:]),np.array_split(groups[key],2)):
                    t=np.vstack(layer)
                    lamps.append(path(t,[(u,.52) for u in np.linspace(.26,.74,len(portion))],1,-15))
                if all(a is not None for a in lamps):setpath(key,np.vstack(lamps))
            key='drlight_'+s+'f'
            file=folder/('headlight_'+s+'.glb')
            if file.exists() and key in groups:
                _,a,idx=read(file)
                t=(a['POSITION'][:,[0,2,1]]*[1000,-1000,1000])[idx]
                t=t[(t[:,:,2].max(1)<150)&(t[:,:,1].min(1)>1500)]
                if len(t) and np.ptp(t[:,:,0])>200:
                    setpath(key,path(t,[(x,.5) for x in np.linspace(.012,.99,len(groups[key]))],1,2))
    return changes

def center_strip(folder,count):
    # Match both halves, including split meshes attached to the boot.
    from covers import groups
    if count<3:return None
    halves=[]
    for side,sign in [('l',-1),('r',1)]:
        candidates=[]
        for f in sorted(folder.glob('*taillight_'+side+'.glb')):
            if '_source_' in f.name:continue
            _,a,idx=read(f)
            xyz=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
            ids=groups(idx,len(xyz))
            for j in np.unique(ids):
                t=xyz[idx[ids==j]]
                lo=t.min((0,1));hi=t.max((0,1))
                w,d,h=hi-lo
                if (65<w<500 and d<125 and 3<h<65 and w>4*h and
                    (hi[1]<-1000 or (hi[1]<-400 and lo[2]>450)) and lo[2]>110 and abs(t[:,:,0]).min()<20
                    and sign*t[:,:,0].mean()>25):
                    candidates.append(t)
        if not candidates:return None
        halves.append(max(candidates,key=lambda t:t[:,:,2].mean()))
    a,b=halves
    if abs(np.ptp(a[:,:,0])-np.ptp(b[:,:,0]))>30:return None
    if np.max(abs(a.mean((0,1))[1:]-b.mean((0,1))[1:]))>20:return None
    strip=np.vstack(halves)
    lo,hi=strip[:,:,0].min(),strip[:,:,0].max()
    out=[]
    for x in np.linspace(lo+.025*(hi-lo),hi-.025*(hi-lo),count):
        cut=section(strip,x)
        if cut is None:return None
        z=(cut[:,2].min()+cut[:,2].max())/2
        y=depth(strip,x,z,-1)
        if not np.isfinite(y):y=cut[:,1].min()
        out.append([x,y-3,z])
    return np.array(out)/1000

def led_faces(folder,side):
    # Skip the longitudinal reflector walls and keep the small optical caps.
    faces=[t.mean((0,1)) for t in components(folder,'head',side)
           if np.ptp(t[:,:,1])<6 and 7<np.ptp(t[:,:,0])<15 and 7<np.ptp(t[:,:,2])<15]
    if not faces:return np.empty((0,3))
    return (np.array(sorted(faces,key=lambda p:p[2]))+[0,3,0])/1000

