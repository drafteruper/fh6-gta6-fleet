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
        require(xyz.shape==(count,3) and np.isfinite(xyz).all(),'invalid fitted path')
        pts[first:first+count,:3]=xyz
        label=info['method']
        if diagnostics is not None:diagnostics.append(dict(model=n,lamp=name,count=count,**info))
        audit.append([name,count,label])
    require((covered==1).all() and np.isfinite(pts).all() and audit,'invalid lamp map '+n)
    return 'fresh '+json.dumps(audit,separators=(',',':'))

def normalize(cls,name,original):
    """Balance paired running lights in private copies of the two arrays."""
    from class_manifest import ref
    rows=lampmap(cls,name)
    counts={roles.get(h):num for h,num,flag,_ in rows.values()}
    wanted={}
    for left,right,minimum in [('taillight_l','taillight_r',42),('drlight_lf','drlight_rf',32)]:
        # Keep the donor's single-lamp flags and sample weights for the P1.
        if name=='mclaren_p1' and left=='taillight_l' and counts.get(left)==counts.get(right)==1:continue
        if left in counts and right in counts:
            target=max(minimum,round((counts[left]+counts[right])/2))
            wanted[left]=wanted[right]=target
    if not any(wanted.get(roles.get(h),num)!=num for h,num,_,_ in rows.values()):return original.copy()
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
            flag=0x40000
        struct.pack_into('<HHI',data,off+8,first,length,flag)
    result=np.asarray(out,dtype='<f4')
    require(len(result)<65536,'oversized point buffer')
    rec[o+112:o+128]=struct.pack('<II',len(result),len(result))+ref(u,cls.append(u,result.tobytes(),16))
    rec[o+168:o+176]=ref(t,cls.append(t,data,16))
    return result
