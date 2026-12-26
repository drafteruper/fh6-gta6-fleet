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
            strip(point(u,b),point(u+du,b),point(u+du,b+db),point(u,b+db))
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
