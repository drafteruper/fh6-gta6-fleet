"""Procedural metal relief on verified emblem recesses, in mm."""
import numpy as np
from covers import groups
from details import read,save

def add(parts,dest,model,issues):
    if model=="m4_g82":return roundels(parts,dest)
    # Small isolated metal inserts can sit flush inside hood paint.
    for part in list(parts):
        if part.get('on') not in ('bonnet','bonnet_mesh') or part['finish']!='metal':continue
        doc,a,i=read(part['file'])
        v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
        w,d,h=np.ptp(v,axis=0)
        if not (25<w<210 and 10<d<110 and h<85 and v[:,1].min()>1650 and abs(v[:,0].max()+v[:,0].min())<45):continue
        slope,intercept=np.polyfit(v[:,1],v[:,2],1)
        if abs(slope)>1.6:continue
        a['POSITION']+=np.array([0,1,slope])*(.0025/np.hypot(1,slope))
        save(dest/(part['name']+'.glb'),doc,a,i)
        # Fill a wide wing-shaped outline with raised feather lines and a centre ring.
        if not (3<w/d<3.6 and 165<w<195 and 20<h<40):continue
        x,y,_=(v.min(0)+v.max(0))/2
        def point(u,b):
            return [x+u,y+b,intercept+slope*(y+b)+5]
        tris=[]
        def strip(a,b,c,d):
            tris.extend([[a,b,c],[a,c,d],[c,b,a],[d,c,a]])
        for sign in (-1,1):
            for j in range(5):
                a=sign*22;b=sign*(77-j*11)
                z=-20+j*6
                strip(point(a,z),point(b,z-1),point(b,z+1),point(a,z+3))
        for angle in np.arange(48)*np.pi/24:
            def ring(r,t):return point(r*np.cos(t),r*.87*np.sin(t))
            t=angle+np.pi/24
            strip(ring(18,angle),ring(22,angle),ring(22,t),ring(18,t))
        for u,b,du,db in [(-8,-10,3,20),(-5,-10,11,3),(-5,-1,11,3),(-5,8,11,3),(5,-8,3,7),(5,2,3,7)]:
            # Viewed from the front, vehicle +X is screen left.
            strip(point(-u,b),point(-u-du,b),point(-u-du,b+db),point(-u,b+db))
        write_relief(parts,dest,tris,'wing_relief')
        parts[-1]['on']=part['on']
    if model not in ('supra_gr','bmw_i8'):return
    toy=model=='supra_gr'
    layer='paint' if toy else 'plastic'
    file=dest/(layer+'.glb')
    vdoc,attrs,idx=read(file)
    v=attrs['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
    ids=groups(idx,len(v))
    if toy:front_supra(parts,dest,issues,v,idx,ids)
    choices=[]
    for k,count in zip(*np.unique(ids,return_counts=True)):
        if count!=(128 if toy else 144):continue
        t=v[idx[ids==k]].reshape(-1,3)
        center=(t.min(0)+t.max(0))/2
        if abs(center[0])<60 and center[1]<-1600 and center[2]>180 and 105<np.ptp(t[:,0])<125 and 75<np.ptp(t[:,2])<120:
            choices.append((center,t))
    if len(choices)!=1:
        issues.append('rear emblem recess uncertain')
        return
    (x,y,z),t=choices[0]
    slope=np.polyfit(t[:,2],t[:,1],1)[0]
    y=np.min(t[:,1]-slope*(t[:,2]-z))-1
    tris=[]
    def band(rx,rz,width,up=0,start=0,end=2*np.pi):
        angle=np.linspace(start,end,65)
        def points(w):
            u=(rx-w)*np.cos(angle)
            h=up+(rz-w)*np.sin(angle)
            return np.column_stack((x+u,y+slope*h,z+h))
        a,b=points(0),points(width)
        for i in range(64):tris.extend([[a[i],a[i+1],b[i]],[b[i],a[i+1],b[i+1]]])
    if toy:
        band(57,40,5)
        band(49,16,5,15)
        band(15,35,5)
    else:
        band(56,53,3)
        band(36,34,2)
        for angle in (0,np.pi):band(34,32,31,0,angle,angle+np.pi/2)
    write_relief(parts,dest,tris,"rear_emblem")

def write_relief(parts,dest,tris,name):
    verts=(np.array(tris)[:,:,[0,2,1]]*[.001,.001,-.001]).astype('<f4')
    normals=np.cross(verts[:,1]-verts[:,0],verts[:,2]-verts[:,0])
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    doc,_,indices=read(dest/'metal.glb')
    path=dest/(name+'.glb')
    save(path,doc,dict(POSITION=verts.reshape(-1,3),NORMAL=normals.repeat(3,axis=0)),np.arange(verts.size//3,dtype=indices.dtype).reshape(-1,3))
    parts.append(dict(name=path.stem,file=str(path),finish='metal',triangles=len(tris),on=None))

def front_supra(parts,dest,issues,v,idx,ids):
    # This oval is in the fixed bumper paint. Fit a local plane to the rim.
    matches=[]
    for k,count in zip(*np.unique(ids,return_counts=True)):
        if count!=128:continue
        t=np.unique(v[idx[ids==k]].reshape(-1,3),axis=0)
        center=(t.min(0)+t.max(0))/2
        if abs(center[0])>60 or center[1]<1600 or center[2]<180:continue
        _,_,axes=np.linalg.svd(t-center,full_matrices=False)
        normal=axes[-1]
        if normal[1]<0:normal=-normal
        if normal[1]<.35 or normal[2]<.35 or abs(normal[0])>.05:continue
        right=np.cross(normal,[0.,0.,1.])
        right/=np.linalg.norm(right)
        up=np.cross(right,normal)
        u,h,d=np.stack([right,up,normal])@(t-center).T
        width,height=np.ptp(u),np.ptp(h)
        if 125<width<140 and 86<height<100 and np.ptp(d)<6:
            matches.append((center+normal*(d.max()+1),right,up,width,height))
    if len(matches)!=1:
        issues.append('front emblem recess uncertain')
        return
    origin,right,up,width,height=matches[0]
    tris=[]
    angles=np.linspace(0,2*np.pi,65)
    for rx,rz,offset in [(57,40,0),(49,16,15),(15,35,0)]:
        def curve(inset):
            u=(rx-inset)*np.cos(angles)*width/116
            h=((rz-inset)*np.sin(angles)+offset)*height/82
            return origin+u[:,None]*right+h[:,None]*up
        a,b=curve(0),curve(5)
        for i in range(64):
            tris.extend([[a[i],b[i],a[i+1]],[b[i],b[i+1],a[i+1]]])
    write_relief(parts,dest,tris,'front_emblem')

def roundels(parts,dest):
    for layer,sign,size in [('metal',1,70),('boot-metal',-1,96)]:
        part=next(p for p in parts if str(p['file'])==str(dest/(layer+'.glb')))
        _,attrs,i=read(part['file'])
        v=attrs['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
        ids=groups(i,len(v))
        options=[]
        for k,c in zip(*np.unique(ids,return_counts=True)):
            if c<80 or c>500:continue
            t=v[i[ids==k]].reshape(-1,3)
            center=(t.min(0)+t.max(0))/2
            if abs(center[0])<5 and center[1]*sign>1900 and abs(np.ptp(t[:,0])-size)<2:options.append((t,center))
        if len(options)!=1:raise ValueError('ambiguous roundel mount')
        t,center=options[0]
        normal=np.linalg.svd(t-center,full_matrices=False)[2][-1]
        if normal[1]*sign<0:normal=-normal
        up=np.array([0,-normal[2]*sign,normal[1]*sign])
        right=np.cross(up,normal)
        center+=normal*(((t-center)@normal).max()+1.2)
        # The trim rim can sit below a convex painted center. Sample the
        # actual skin under the disc before placing its dark backing.
        from lighting import depth
        _,body,faces=read(dest/('paint.glb' if sign>0 else 'boot-paint.glb'))
        skin=(body['POSITION'][:,[0,2,1]]*[1000,-1000,1000])[faces]
        skin=skin[(abs(skin-center).min(axis=1)<size).all(axis=1)]
        lift=0.
        for a in np.arange(16)*np.pi/8:
            for r in (0,.22,.43):
                x,y,z=center+size*r*(right*np.cos(a)+up*np.sin(a))
                hit=depth(skin,x,z,sign)
                if np.isfinite(hit) and abs(hit-y)<15:
                    lift=max(lift,(hit-y)*normal[1]+1.2)
        center+=normal*lift
        def pt(r,a,h):
            return center+size*.5*r*(right*np.cos(a)+up*np.sin(a))+normal*h
        for mat in ('rubber','metal'):
            tris=[]
            def arc(lo,hi,a,b,h):
                for u,w in zip(np.linspace(a,b,65)[:-1],np.linspace(a,b,65)[1:]):
                    tris.append([pt(lo,u,h),pt(hi,u,h),pt(hi,w,h)])
                    if lo:tris.append([pt(lo,u,h),pt(hi,w,h),pt(lo,w,h)])
            if mat=='rubber':arc(0,.99,0,2*np.pi,0)
            else:
                arc(.91,.99,0,2*np.pi,.6)
                arc(.61,.65,0,2*np.pi,.6)
                for a in (0,np.pi):arc(0,.61,a,a+np.pi/2,.6)
            write_relief(parts,dest,tris,('nose' if sign>0 else 'trunk')+'_roundel_'+mat)
            parts[-1].update(on=part.get('on'),finish=mat)
# Recess guides are longitudinal/vertical positions in the fitted body, mm.
# Relief is projected onto the local skin and inherits the surface attachment.
GUIDES={
'mc20':('trident',2369,21,55),
'gtb296':('horse',2366,-107,35),'revuelto':('bull',2510,-66,56),
'lt765':('speed',2270,118,110),'f40':('horse',2130,-193,30),
'countach':('bull',2015,-142,46),'elise':('lotus',1845,22,62),
'valk':('wing',2094,-57,126),'sesto':('bull',2275,-90,60),
'supra92':('toyota',2210,72,105),'avent':('bull',2434,230,70),
'bmw_i8':('bmw',2350,229,81),'hur_evo':('bull',2305,119,62),
'amg_one':('star',2290,172,137),'porsche_992':('crest',2044,87,54),
'gr86':('toyota',2120,143,110),'m3_e92':('bmw',2186,231,83),
'ferrari_488p':('horse',2378,-47,32),'civic_fk8':('honda',2169,221,136),
'jesko':('crest',2164,-76,41),'viper_acr':('snake',2142,225,64),
'enzo':('horse',2485,88,36),'eclips':('diamond',2230,75,90),
'm3_e46':('bmw',2074,253,78),'c63_amg':('star',2323,57,178)}
REAR={'m3_e92':('bmw',-2213,426,70),'m3_e46':('bmw',-2100,455,75),'civic_fk8':('honda',-2180,438,100)}

def relief(parts,dest,model,issues):
    for sign,table in [(1,GUIDES),(-1,REAR)]:
        if model not in table:continue
        kind,y,z,width=table[model]
        best=None
        for part in parts:
            if part['finish'] not in ('paint','metal','plastic','rubber','carbon') or part['name'].startswith(('bay','door','steer')):continue
            # Do not mount body emblems on a recessed grille or inner liner.
            if kind in ('trident','lotus','snake') or (kind=='honda' and sign<0):
                if part['finish']!='paint':continue
            _,a,idx=read(part['file'])
            v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
            t=v[idx]
            t=t[(t[:,:,0].min(1)<=1)&(t[:,:,0].max(1)>=-1)]
            if not len(t):continue
            # Closest point on the centreline section of the body.
            edges=np.concatenate([t[:,[i,(i+1)%3]] for i in range(3)])
            edges=edges[edges[:,0,0]*edges[:,1,0]<=0]
            if not len(edges):continue
            a,b=edges.transpose(1,0,2)
            u=-a[:,0]/np.where(abs(b[:,0]-a[:,0])<1e-6,1,b[:,0]-a[:,0])
            hits=a+(b-a)*u[:,None]
            dist=np.linalg.norm(hits-[0,y,z],axis=1)
            j=dist.argmin()
            if best is None or dist[j]<best[0]:best=(dist[j],hits[j],v,part)
        if best is None or best[0]>170:
            issues.append(kind+' badge has no close surface');continue
        _,o,v,part=best
        near=v[(np.linalg.norm(v-o,axis=1)<max(60,width*.85))&(abs(v[:,0])<width*.58)]
        normal=np.array([0.,float(sign),.65 if sign>0 else .1])
        if len(near)>5:
            normal[1:]=np.linalg.eigh(np.cov(near[:,1:].T))[1][:,0]
            if normal[1]*sign<0:normal=-normal
            if normal[2]<-.35:normal=np.array([0.,float(sign),.45])
        normal/=np.linalg.norm(normal)
        up=np.array([0,-normal[2],normal[1]])*sign
        right=np.array([-sign,0,0])
        if len(near):
            high=np.percentile((near-o)@normal,90)
            o=o+normal*min(9,max(0,high))
        o=o+normal*2.5
        # A flush bright outline disappears on pale paint. Back the badge
        # with a thin, inset dark field that follows the same moving panel.
        if kind in ('lotus','bull','crest','snake','trident','honda','star','bmw'):
            if kind in ('bull','crest','snake'):
                shape=[(-.93,1),(0,1.18),(.93,1),(.72,-.3),(0,-1.1),(-.72,-.3)]
            elif kind=='honda':
                shape=[(-.86,.65),(.86,.65),(.77,-.64),(-.77,-.64)]
            else:
                rx,rz=(.78,.98) if kind=='trident' else (.94,.94)
                shape=[(rx*np.cos(t),rz*np.sin(t)) for t in np.arange(40)*np.pi/20]
            center=o-normal*.9
            rim=[center+(right*x+up*z)*width*.49 for x,z in shape]
            base=[]
            for a,b in zip(rim,rim[1:]+rim[:1]):
                base.extend([[center,a,b],[center,b,a]])
            write_relief(parts,dest,base,('front_' if sign>0 else 'rear_')+kind+'_field')
            parts[-1].update(on=part.get('on'),finish='rubber')
        tris=[]
        def pt(x,h):return o+(x*right+h*up)*width*.5
        def stroke(points,w=.082):
            for a,b in zip(points,points[1:]):
                x,h=np.subtract(b,a);off=np.array([-h,x])*w/(2*max(1e-6,np.hypot(x,h)))
                A,B,C,D=[pt(*p) for p in (a+off,b+off,b-off,a-off)]
                tris.extend([[A,B,C],[A,C,D],[C,B,A],[D,C,A]])
        def oval(rx,rz,h=0,w=.08):
            stroke([(rx*np.cos(a),rz*np.sin(a)+h) for a in np.linspace(0,np.pi*2,49)],w)
        if kind in ('star','bmw','lotus'):
            oval(.94,.94)
            if kind=='star':
                for a in np.arange(3)*2*np.pi/3:stroke([(0,0),(np.sin(a)*.92,np.cos(a)*.92)],.11)
            if kind=='bmw':
                oval(.64,.64)
                for a in np.linspace(.02,1.55,23):
                    for s in (1,-1):stroke([(0,0),(s*.61*np.cos(a),s*.61*np.sin(a))],.055)
            if kind=='lotus':stroke([(-.74,.36),(.74,.36),(0,-.73),(-.74,.36)])
        elif kind=='trident':
            oval(.78,.98)
            stroke([(0,-.68),(0,.73)],.1)
            stroke([(-.48,.46),(-.34,-.14),(0,-.3),(.34,-.14),(.48,.46)],.11)
            stroke([(-.36,-.44),(.36,-.44)],.12)
        elif kind=='toyota':oval(.96,.66);oval(.25,.6);oval(.8,.24,.26)
        elif kind=='honda':
            stroke([(-.86,.65),(.86,.65),(.77,-.64),(-.77,-.64),(-.86,.65)])
            for s in (-1,1):stroke([(s*.44,.55),(s*.3,.02),(s*.38,-.56)],.16)
            stroke([(-.33,0),(.33,0)],.16)
        elif kind=='diamond':
            for a in np.arange(3)*2*np.pi/3:stroke([(x*np.cos(a)-h*np.sin(a),x*np.sin(a)+h*np.cos(a)) for x,h in [(0,0),(.25,.45),(0,.94),(-.25,.45),(0,0)]],.16)
        elif kind=='wing':
            for s in (-1,1):stroke([(0,.15),(s,.18),(s*.58,-.08),(0,-.18),(0,.15)])
        elif kind=='speed':stroke([(-.92,-.09),(.45,.12),(.92,.08),(.52,-.1)])
        else:
            if kind=='horse':stroke([(-.92,1.38),(.92,1.38),(.92,-1.38),(-.92,-1.38),(-.92,1.38)])
            else:stroke([(-.93,1), (0,1.18),(.93,1),(.72,-.3),(0,-1.1),(-.72,-.3),(-.93,1)])
            if kind in ('horse','crest'):stroke([(-.55,.42),(-.14,.89),(.26,.42),(-.15,-.25),(.32,-.84)],.18)
            if kind=='crest':
                for h in (.65,.25,-.15):stroke([(-.6,h),(.6,h)])
            if kind=='bull':stroke([(-.67,.54),(-.4,.16),(.4,.16),(.68,.54),(.32,.1),(0,-.49),(-.32,.1),(-.67,.54)],.12)
            if kind=='snake':stroke([(-.57,.6),(.57,.6),(-.46,-.1),(.24,-.35)],.14)
        write_relief(parts,dest,tris,('front_' if sign>0 else 'rear_')+kind+'_relief')
        parts[-1]['on']=part.get('on')
