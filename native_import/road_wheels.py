"""Match road rims by radial silhouette and spoke repetition. Only edit local recipes."""
from pathlib import Path
import numpy as np
import struct,json,re
from fit import require
import struct
def blocks(b):
 table=struct.unpack_from('<Q',b,56)[0]-0x50000000
 return [(kind,n,ptr-0x50000000) for kind,n,ptr in struct.iter_unpack('<IIQ',b[table:table+16*struct.unpack_from('<H',b,76)[0]])]
def recipe_lists(b):
 table=blocks(b)
 for k,l,o in table:
  if k!=0x51019114:continue
  require(l%144==0,'unknown wheel recipe stride')
  for j in range(o,o+l,144):
   n,cap,ref=struct.unpack_from('<IIQ',b,j+32)
   if not n:continue
   kind,size,base=table[(ref&0xfffff)-1];off=ref>>20
   require(kind==74 and n==cap and off+n*4<=size,'unknown wheel recipe list')
   yield j+32,(ref&0xfffff)-1,{pos:struct.unpack_from('<I',b,pos)[0] for pos in range(base+off,base+off+n*4,4)}

def recipes(b):
    for _,_,row in recipe_lists(b):yield row

def complete(data,names,choices):
    # Keep the original hash arrays intact for other references. Extend only
    # the affected trim arrays in a relocated copy of their hash block.
    lists=list(recipe_lists(data))
    if not any(set(choices)=={names[x].split('_')[0] for x in row.values() if x in names}
               for _,_,row in lists):return 0
    groups={}
    for at,index,row in lists:
        kinds=[names[x].split('_')[0] for x in row.values() if x in names]
        missing=[v for k,v in choices.items() if k not in kinds]
        if missing and len(kinds)==len(set(kinds)):
            groups.setdefault(index,[]).append((at,list(row.values())+missing))
    if not groups:return 0
    end=len(data)-32
    require(data[-32:-24]==b'VCSLIKE\0' and data[-16:-8]==b'VCSVIRT\0' and
            struct.unpack_from('<Q',data,len(data)-8)[0]==end and end%16==0,
            'expected tagged virtual vehicle metadata')
    table=struct.unpack_from('<Q',data,56)[0]-0x50000000
    for index,rows in groups.items():
        kind,size,start=blocks(data)[index]
        require(kind==74 and start>=96 and start+size<=end and size%4==0,'unexpected hash block')
        buf=data[start:start+size]
        for at,values in rows:
            struct.pack_into('<IIQ',data,at,len(values),len(values),(len(buf)<<20)|(index+1))
            buf.extend(struct.pack('<%dI'%len(values),*values))
        require(len(buf)<=65536,'oversize wheel hash block')
        base=end if end%65536+len(buf)<=65536 else (end+65535)&~65535
        struct.pack_into('<IQ',data,table+16*index+4,len(buf),0x50000000+base)
        data[end:end]=bytes(base-end)+buf+bytes(-len(buf)%16)
        end=len(data)-32
    struct.pack_into('<Q',data,end+24,end)
    for (_,_,old),new in zip(lists,recipes(data),strict=True):
        require([x for x in old.values() if x not in names]==[x for x in new.values() if x not in names],
                'non-wheel trim changed')
    return sum(map(len,groups.values()))

def geometry(path,material=None):
    b=path.read_bytes()
    end=20+struct.unpack_from('<I',b,12)[0]
    doc=json.loads(b[20:end])
    def array(i):
        a=doc['accessors'][i]
        view=doc['bufferViews'][a['bufferView']]
        dt={5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]
        width=3 if a['type']=='VEC3' else 1
        start=end+8+view.get('byteOffset',0)+a.get('byteOffset',0)
        return np.ndarray((a['count'],width),dt,b,start,strides=(view.get('byteStride',width*np.dtype(dt).itemsize),np.dtype(dt).itemsize))
    triangles=[]
    for mesh in doc['meshes']:
        if material and mesh.get('name')!='WheelLF':continue
        for prim in mesh['primitives']:
            if material and doc['materials'][prim['material']]['name']!=material:continue
            triangles.append(array(prim['attributes']['POSITION'])[array(prim['indices']).reshape(-1,3)])
    if not triangles:return None
    return np.vstack(triangles).astype(float)

def signature(t):
    # Radial occupancy excludes the tire, barrel and hub. Fourier magnitudes ignore rotation.
    v=t[:,:,1:]
    radius=np.ptp(v,axis=(0,1)).max()/2
    v=(v-(v.min((0,1))+v.max((0,1)))/2)/radius
    angles=np.arange(180)*np.pi/90
    q=(np.array([.39,.51,.65,.76,.83])[:,None,None]*np.stack([np.cos(angles),np.sin(angles)],axis=1)).reshape(-1,2)
    a,b,c=v.transpose(1,0,2)
    u=b-a;w=c-a
    det=u[:,0]*w[:,1]-w[:,0]*u[:,1]
    keep=(abs(det)>1.e-7)&(np.linalg.norm(v,axis=2).min(1)<.91)
    a,u,w,det=[x[keep] for x in (a,u,w,det)]
    hits=[]
    for batch in np.array_split(q,30):
        dx,dy=(batch[:,None,:]-a).transpose(2,0,1)
        i=(dx*w[:,1]-dy*w[:,0])/det
        j=(dy*u[:,0]-dx*u[:,1])/det
        hits.append(((i>=0)&(j>=0)&(i+j<=1)).any(1))
    occ=np.concatenate(hits).reshape(5,-1)
    spec=abs(np.fft.rfft(occ,axis=1))[:,:31]/180
    spec[:,0]*=.4
    return spec

def patch(data,folder,spec):
    if not spec.get('road_wheels',True):return {'status':'disabled'}
    cat=json.loads(Path(__file__).with_name('road_wheels.json').read_text())
    names={int(k,16):v for k,v in cat['models'].items()}
    # A separate trunk or badge extraction can be enumerated before the body.
    src=folder/'cars'/(spec['source']+'.glb')
    if not src.exists():
        candidates=[f for f in (folder/'cars').glob('*.glb') if '.' not in f.stem]
        if len(candidates)!=1:return {'status':'ambiguous source'}
        src=candidates[0]
    rim=geometry(src,'Rim')
    tyre=geometry(src,'Tyre')
    if rim is None or tyre is None:return {'status':'source unavailable'}
    ratio=float(np.ptp(rim[:,:,1])/np.ptp(tyre[:,:,1]))
    sig=signature(rim)
    if not .48<ratio<.94 or sig[:,1:].max()<.025:return {'status':'uncertain source','ratio':ratio}
    def distance(feature):
        other=np.asarray(feature)
        # Prefer similar open area and number of repeated spokes over a solid disc.
        power=lambda x: np.linalg.norm(x[:,3:21],axis=0)
        a,b=power(sig),power(other)
        # Strong spoke fundamentals should outweigh a marginally closer
        # open-area match. Avoid mistaking split-spoke harmonics for density.
        def fundamental(s):
            peak=np.argmax(s)
            half=(peak+3)//2-3
            if (peak+3)%2==0 and half>=0 and s[half]>.54*s[peak]:return half
            return peak
        mismatch=fundamental(a)!=fundamental(b)
        penalty=.34 if a.max()>.12 and b.max()>.12 else .16
        return float(np.linalg.norm(sig-other)+.65*np.linalg.norm(sig[:,0]-other[:,0])
                     +penalty*mismatch+.3*np.linalg.norm(a-b))
    score,model=min((distance(feature),name) for name,feature in cat['features'].items())
    # The converted rim is normalized to ~73% even on a 60-series tire.
    # Prefer the stock axle specifications over this synthetic sidewall.
    settings=json.loads(Path(__file__).with_name('drive_profiles.json').read_text()).get(spec['model'],{})
    dimensions=spec.get('tires') or settings.get('tires',{})
    sizes={}
    for axle in ('front','rear'):
        match=re.fullmatch(r'(\d{3})/(\d{2})\s*R(\d{2})',str(dimensions.get(axle,'')).upper())
        if not match:continue
        width,aspect,inches=map(int,match.groups())
        if 125<=width<=425 and 20<=aspect<=85 and 12<=inches<=26:
            sizes[axle]=dict(width=width,aspect=aspect,inches=inches,diameter_mm=round(inches*25.4+width*aspect*.02,1))
    low=ratio>=.705
    if len(sizes)==2:low=max(v['aspect'] for v in sizes.values())<=45
    tire='tyre_lowpro_001' if low else 'tyre_car_001'
    choices={'rim':next(k for k,v in names.items() if v==model),'tyre':0xe00aa295 if tire=='tyre_lowpro_001' else 0x56544852}
    require(names[choices['tyre']]==tire,'unrecognized road tyre')
    filled=complete(data,names,choices)
    before=list(recipes(data))
    edits={};partial=0
    for row in before:
        matched=[(pos,names[x].split('_')[0]) for pos,x in row.items() if x in names]
        if sorted(kind for pos,kind in matched)!=['rim','tyre']:partial+=1
        for pos,kind in matched:edits[pos]=choices[kind]
    for pos,val in edits.items():struct.pack_into('<I',data,pos,val)
    after=list(recipes(data))
    require(len(before)==len(after) and all(b=={k:edits.get(k,v) for k,v in a.items()} for a,b in zip(before,after)),'wheel verification failed')
    return dict(status='matched' if edits and not partial else 'partial' if edits else 'no wheel slots',rim=model,tyre=tire,stock_sizes=sizes,ratio=round(ratio,3),distance=round(score,3),recipes=len(before),completed=filled,partial=partial,slots=len(edits))
