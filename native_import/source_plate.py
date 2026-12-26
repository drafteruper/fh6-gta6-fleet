"""Use plate attachment transforms and a sampled rear panel. Coordinates in mm."""
import zipfile,struct
import numpy as np
from lighting import depth
def records(z):
 for path in z.namelist():
  if not any(d in path.lower() for d in ('/plate/','/plates/')) or not path.lower().endswith('.modelbin'):continue
  b=z.read(path);bones=[]
  for j in range(struct.unpack_from('<I',b,16)[0]):
   tag,_,_,i,l,_=struct.unpack_from('<4s5I',b,20+j*24)
   if tag==b'lekS':
    k=i+2
    for _ in range(struct.unpack_from('<H',b,i)[0]):
     ln=struct.unpack_from('<I',b,k)[0];k+=4
     name=b[k:k+ln].decode();k+=ln
     parent=struct.unpack_from('<h',b,k)[0];k+=6
     mat=np.frombuffer(b,'<f4',16,k).reshape(4,4);k+=64
     if parent>=0:mat=mat@bones[parent][1]
     bones.append((name,mat))
   if tag==b'hseM' and l>=42:
    a=np.frombuffer(b,'<f4',8,i+l-32)
    bone=struct.unpack_from('<H',b,i+8)[0]
    if not (.11<a[0]<.34 and .04<a[1]<.14 and bone<len(bones)):continue
    key,mat=bones[bone]
    center=(np.r_[a[4:7],1.]@mat)[:3]
    if np.isfinite(center).all() and center[2]<-1:yield path,key,center
    break

def placement(archive,fit,skin):
    shift=np.array(fit['to'])-np.array(fit['from'])
    with zipfile.ZipFile(archive) as z:
        choices=sorted(records(z),key=lambda k:('_a.' not in k[0].lower(),k[0]))
    for path,bone,c in choices:
        x,y,h=(c[[0,2,1]]+shift)*1000
        if not (abs(x)<100 and -3200<y<-1300 and -350<h<1100):continue
        panel=skin[(skin[:,:,1].min(1)<-1200)&(skin[:,:,0].min(1)<x+150)&(skin[:,:,0].max(1)>x-150)]
        heights=np.array([-65.,-35.,0.,35.,65.])
        samples=np.array([[depth(panel,x+u,h+v,-1) for u in (-138,0,138)] for v in heights])
        if not np.isfinite(samples).all():continue
        slope,mid=np.polyfit(heights,samples.mean(1),1)
        style='panel'
        if abs(slope)>.55 or abs(mid-y)>65 or abs(samples-(mid+heights[:,None]*slope)).max()>14:
            # Recesses can have gaps or steps. Fit the nearest contiguous face.
            outer=np.min(samples,axis=1)
            valid=np.abs(outer-y)<62
            if valid.sum()<3:continue
            slope=float(np.median(np.diff(outer[valid])/np.diff(heights[valid])))
            slope=np.clip(slope,-.55,.55)
            mid=np.min(outer-heights*slope)
            if abs(mid-y)>55:continue
            style='stepped panel'
        cy=float(min(np.min(samples-heights[:,None]*slope)-5,y))
        return dict(path=path,bone=bone,method=style,center=[float(x),cy,float(h)],angle=float(np.degrees(np.arctan(slope))))
    return open_plate(skin)

def open_plate(skin):
    # A plate-sized cutout has no central face. Require a symmetric, continuous rim.
    panel=skin[(skin[:,:,1].min(1)<-1450)&(np.abs(skin[:,:,0]).min(1)<240)]
    if not len(panel):return None
    samples=[]
    for z in range(-200,501,10):
        ring=[depth(panel,x,z,-1) for x in (-185,185)]
        if not np.isfinite(ring).all() or abs(ring[0]-ring[1])>12:continue
        inside=[depth(panel,x,z,-1) for x in (-130,0,130)]
        if all(not np.isfinite(y) or y>max(ring)+75 for y in inside):
            samples.append((z,min(ring)))
    if len(samples)<13:return None
    a=np.asarray(samples)
    groups=np.split(a,np.where(np.diff(a[:,0])>10)[0]+1)
    candidates=[g for g in groups if 13<=len(g)<=19 and np.ptp(g[:,1])<35]
    if len(candidates)!=1:return None
    g=candidates[0]
    mid=g[:,0].mean()
    if not all(np.isfinite(depth(panel,0,mid+dz,-1)) for dz in (-100,100)):return None
    slope=np.polyfit(g[:,0]-mid,g[:,1],1)[0]
    return dict(method='open panel',center=[0.,float(np.min(g[:,1]-(g[:,0]-mid)*slope)-8),float(mid)],angle=float(np.degrees(np.arctan(slope))))

def fit_plate(rig,plate):
    from fit import require
    i=rig.index('plate_r')
    parent=rig.parents[i]
    require(i not in rig.parents and np.allclose(rig.world[parent,:3,:3],np.eye(3),atol=1e-4) and rig.loc[i,0,0]<-.95,'unsupported plate hierarchy')
    center=np.array(plate['center'])
    angle=np.radians(plate['angle'])
    c,s=np.cos(angle),np.sin(angle)
    rot=np.array([[-1.,0,0],[0,-c,s],[0,s,c]])
    rig.move('plate_r',center-rig.position('plate_r'),'anchor')
    np.frombuffer(rig.d,'<f4',4,rig.base+80*i)[:]=[0,np.sin(angle/2),np.cos(angle/2),0]
    rig.loc[i,:3,:3]=rot
    rig.world[i,:3,:3]=rot
    rig.inv[i,:3,:3]=rot.T
    rig.inv[i,3,:3]=-rig.world[i,3,:3]@rot.T
    for k in ('platelight','platelight1'):
        if k in rig.names:
            current=rig.position(k)
            x=current[0] if 'platelight1' in rig.names else center[0]
            target=center+[x-center[0],80*s-12,80*c]
            rig.move(k,target-current,'anchor')

def align_lamps(name,work,pts,donor,rig):
    from fit import Rig,require
    if name=='supra_gr':return []
    path=next((work/'unadjusted').rglob(name+'.zft'),None)
    if not path:return []
    original=Rig(bytearray(path.read_bytes()))
    changed=[]
    for lamp in ('platelight','platelight1'):
        if lamp not in original.names:continue
        offset=donor[:,:3]*1000-original.position(lamp)
        ids=np.where((abs(offset[:,0])<(4 if 'platelight1' in original.names else 55))&(np.max(abs(offset[:,1:]),axis=1)<6))[0]
        if len(ids)>1 and 'platelight1' in original.names:ids=[min(ids,key=lambda i:np.linalg.norm(offset[i]))]
        if len(ids)>2:continue
        for i in ids:
            target=rig.position(lamp).copy()
            if len(ids)==2:target[0]+=offset[i,0]
            pts[i,:3]=target/1000
            changed.append(int(i))
    return changed

def rear_functions(name,folder,pts):
    from details import read
    from lighting import depth
    from fit import require
    if name not in ('rs6_avant','supra_gr','wrx_sti'):return
    require(len(pts)=={'rs6_avant':26,'wrx_sti':644,'supra_gr':15}[name],'unexpected rear light layout')
    for side,sign in [('l',-1),('r',1)]:
        def put(i,x,z,inset,part=''):
            _,a,f=read(folder/(part+'taillight_'+side+'_cover.glb'))
            tri=(a['POSITION'][:,[0,2,1]]*[1000,-1000,1000])[f]
            y=depth(tri,x,z,-1)
            require(np.isfinite(y),'rear point misses lens')
            pts[i,:3]=np.array([x,y+inset,z])/1000
        if name=='supra_gr':
            put(6 if sign<0 else 4,sign*625-13.615,554,8)
        elif name=='rs6_avant':
            # Keep the running point between the hatch lens and its backing.
            put(13 if sign<0 else 20,sign*545,315,4,'boot_mesh-')
            put(16 if sign<0 else 18,sign*699,322,14)
            put(15 if sign<0 else 19,sign*566,315,12,'boot_mesh-')
        else:
            for start,count,low,high,z in [(309 if sign<0 else 316,6,638,706,294),(626 if sign<0 else 635,8,565,631,302)]:
                for j,x in enumerate(np.linspace(low,high,count)):
                    put(start+j,sign*x,z,18)
            put(634 if sign<0 else 643,sign*580,252,10)
