from pathlib import Path
import json,sys,numpy as np,struct,zlib
sys.path.insert(0,str(Path.cwd()/'native_import'))
from details import read
from road_wheels import geometry
p=Path(__file__).parent
root=Path(sys.argv[1])
out=Path(sys.argv[2])
colors=['e64827','acc4da','f4b914','3d9be7','ec4841','60caac','e6ebf3','f4bc39','6185ec','e0ebf5','ee4533','ffcf28','4c9bee','4679d8','9db4c8','f24b30','fc8623','e7e7ee','fac729','54c9cd','4f84ff','e0dae9','fb7422','e2e8ed','96d544','ef3a39','61bb90','f4c332']
W,H=640,288
az=.77; el=.135
M=np.array([[np.sin(az),-np.cos(az),0],[0.,0.,-1],[np.cos(az),np.sin(az),0]])
M[1:]=np.array([[np.cos(el),np.sin(el)],[-np.sin(el),np.cos(el)]])@M[1:]
M[:,0]*=-1
M[0]*=-1
def draw(d,info,color):
 tris=[];cols=[]
 for f in sorted(d.glob('*.glb')):
  name=f.stem
  if 'guide' in name:continue
  _,a,i=read(f)
  v=a['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
  normal=a['NORMAL'][:,[0,2,1]]*[1,-1,1]
  t=v[i]
  n=normal/np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-6)
  eye=M[2]
  facing=np.abs(n@eye)
  refl=2*(n@eye)[:,None]*n-eye
  rx,ry,rz=refl.T
  height=np.clip((v[:,2]+340)/1350,0,1)
  l=np.clip(n@[-.38,.30,.85],0,1)
  sky=np.clip(.53+rz*.67,0,1)
  stripe=np.exp(-((rz-.51+.12*rx)/.075)**2)*(.28+.72*np.clip(1-ry,0,1))
  ceiling=np.exp(-((ry+.42)/.13)**2)*np.clip(rz*2,0,1)
  edge=(1-facing)**3
  soft=np.exp(-((rz-.78)/.22)**2)
  gloss=(stripe*74+ceiling*84+soft*29+edge*58+sky*12)*(.48+.55*height)
  light=(.31+.45*l+.31*height+.12*sky)
  c=np.array([22,25,33])*light[:,None]+gloss[:,None]*.18
  if 'paint' in name:
   c=color*light[:,None]+gloss[:,None]*[.95,.98,1.04]+(sky*height)[:,None]*[2,6,11]
  elif 'headlight' in name or 'frontglass' in name:
   c=np.array([76,93,119])*(.38+l[:,None])+gloss[:,None]*1.25+110*facing[:,None]**18
  elif 'taillight' in name:c=np.array([178,9,19])*(.45+l[:,None])+gloss[:,None]*.7
  elif 'glass' in name:
   c=np.array([9,15,24])+sky[:,None]*[17,25,37]+gloss[:,None]*.55+height[:,None]**3*[16,22,31]
  elif 'metal' in name:c=np.array([99,106,120])*(.25+sky[:,None])+gloss[:,None]
  tris.append(t@M.T);cols.append(c[i])
 rig=next(iter(info['rig'].values()))
 src=next((d.parent/'cars').glob('*.glb'))
 rim=geometry(src,'Rim')
 if rim is not None:
  rim=rim-((rim.max((0,1))+rim.min((0,1)))/2)
  rim=rim[:,:,[0,2,1]]/np.ptp(rim[:,:,2])
  rim[:,:,0]/=np.ptp(rim[:,:,0])
 for k in ['wheel_lf','wheel_rf','wheel_lr','wheel_rr']:
  x,y,z=rig[k][2];r=info['wheel_check'][k]['diameter_mm']/2
  side=np.sign(x);width=info['wheel_check'][k].get('tire_width_mm',225)
  ratio=float(np.clip(info.get('road_wheels',{}).get('ratio',.73),.58,.88))
  if rim is not None:
   rv=rim*[width*side,2*r*ratio,2*r*ratio]+[x+side*width*.015,y,z]
   normal=np.cross(rv[:,1]-rv[:,0],rv[:,2]-rv[:,0])
   normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-9)
   brightness=52+145*np.abs(normal@[.72,-.2,.63])**3+50*(rim[:,:,0].mean(1)>.42)
   tris.append(rv@M.T);cols.append(np.repeat(brightness[:,None,None]*np.array([.97,.98,1]),3,axis=1))
  rings=[]
  for dx,rad in [(-.5,1),(.38,1),(.5,.92),(.49,ratio),(.16,ratio-.01),(.12,.15),(.12,0)]:
   ang=np.linspace(0,np.pi*2,81)
   rings.append(np.stack([x+side*width*dx+0*ang,y+r*rad*np.cos(ang),z+r*rad*np.sin(ang)],1))
  for j,(u,b) in enumerate(zip(rings,rings[1:])):
   for face in [[u[:-1],u[1:],b[:-1]],[u[1:],b[1:],b[:-1]]]:
    tris.append(np.stack(face,1)@M.T)
    tint=np.ones(80)*[23,41,29,142,48,162][j]
    if j==4 and rim is None:tint[np.arange(80)%10<2]=172
    cols.append(np.repeat(tint[:,None,None]*np.array([.93,.96,1]),3,axis=1))
 t=np.concatenate(tris);c=np.clip(np.vstack(cols),0,255).astype('u1')
 t[:,:,:2]*=(12200/(12200-t[:,:,2:]))
 mid=(t.max((0,1))+t.min((0,1)))/2
 scale=min((W-22)/np.ptp(t[:,:,0]),(H-14)/np.ptp(t[:,:,1]))
 t=(t-mid)*scale+[W/2,H/2,0]
 canvas=np.zeros((W*H,4),'u1');dep=np.full(W*H,-np.inf)
 for start in range(0,len(t),3000):
  a=t[start:start+3000];mn=np.ceil(a[:,:,:2].min(1)).astype(int);mx=np.floor(a[:,:,:2].max(1)).astype(int)
  w,h=(mx-mn+1).T;cnt=w*h
  ids=np.repeat(np.arange(len(a)),cnt)
  if not len(ids):continue
  j=np.arange(len(ids))-np.repeat(cnt.cumsum()-cnt,cnt)
  x,y=(mn[ids]+np.stack([j%w[ids],j//w[ids]],1)).T
  A,B,C=a.transpose(1,0,2);U=B-A;V=C-A
  det=(U[:,0]*V[:,1]-U[:,1]*V[:,0])[ids]
  det[abs(det)<1e-9]=np.nan
  dx=x-A[ids,0];dy=y-A[ids,1]
  u=(dx*V[ids,1]-dy*V[ids,0])/det;v=(dy*U[ids,0]-dx*U[ids,1])/det
  ok=(u>=0)&(v>=0)&(u+v<=1)
  z=(A[ids,2]+u*U[ids,2]+v*V[ids,2])[ok];pix=(x+y*W)[ok]
  np.maximum.at(dep,pix,z);hit=dep[pix]==z
  weights=np.stack([1-u-v,u,v],1)[ok][hit]
  canvas[pix[hit],:3]=np.einsum('ij,ijk->ik',weights,c[start+ids[ok][hit]])
  canvas[pix[hit],3]=255
 # Short-range ambient occlusion inside vents, wheel arches and panel gaps.
 depth=dep.reshape(H,W)
 ao=np.zeros_like(depth)
 for dx,dy in [(3,0),(-3,0),(0,3),(0,-3),(6,5),(-6,5),(6,-5),(-6,-5)]:
  diff=np.roll(depth,(dy,dx),(0,1))-np.where(np.isfinite(depth),depth,0)
  ao+=np.clip((diff-4)/8,0,1)*np.clip((125-diff)/60,0,1)
 canvas[:,:3]=(canvas[:,:3]*(1-.068*ao.ravel()[:,None])).astype('u1')
 yy,xx=np.ogrid[:H,:W]
 mask=canvas[:,3].reshape(H,W)==0
 shadow=0
 for k in ['wheel_lf','wheel_rf','wheel_lr','wheel_rr']:
  x,y,z=rig[k][2];z-=info['wheel_check'][k]['diameter_mm']/2
  pt=M@[x,y,z];pt[:2]*=12200/(12200-pt[2])
  a,b=(pt[:2]-mid[:2])*scale+[W/2,H/2]
  shadow+=np.exp(-((xx-a)/52)**2-((yy-b)/9)**2)*122
  shadow+=np.exp(-((xx-(a*.55+W*.225))/172)**2-((yy-b+2)/24)**2)*78
 canvas[mask.ravel(),:3]=[15,19,30]
 canvas[mask.ravel(),3]=np.minimum(202,shadow[mask])
 img=canvas.reshape(H//2,2,W//2,2,4).mean((1,3))
 img[:,:,:3]*=255/np.maximum(img[:,:,3:],1)
 return np.clip(img,0,255).astype('u1')
entries=json.load(open(root/'lighting-inputs.json'))
catalog=[line.split('\t')[0] for line in (p/'garage-catalog.tsv').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
if len(set(catalog))!=len(catalog) or set(entries)!=set(catalog):
 raise ValueError('Reconcile the garage catalog and build inputs before replacing the cards.')
entries={name:entries[name] for name in catalog}
with open(out,'wb') as stream:
 for j,(n,(_,work)) in enumerate(entries.items()):
  if len(sys.argv)>3 and j>=int(sys.argv[3]):break
  f=Path(work);a=json.load(open(f.parent/(n+'.json')))
  im=draw(f/n/'detail',a,np.array(list(bytes.fromhex(colors[j%len(colors)]))))
  stream.write(im.tobytes());print(n,flush=True)



