"""Recover unlabelled lid geometry using the source zip's stock trunk assembly."""
import copy,json,struct,zipfile
import numpy as np
from fit import require

def glb(path):
    b=path.read_bytes()
    end=20+struct.unpack_from('<I',b,12)[0]
    return json.loads(b[20:end]),bytearray(b[end+8:])
def save(path,j,b):
    j['buffers'][0]['byteLength']=len(b)
    header=json.dumps(j,separators=(',',':')).encode()
    header+=b' '*(-len(header)%4)
    path.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(header)+len(b),len(header),0x4e4f534a)+header+struct.pack('<II',len(b),0x004e4942)+b)
def triangles(j,b,prim):
    def array(ix):
        a=j['accessors'][ix];v=j['bufferViews'][a['bufferView']]
        require('byteStride' not in v,'unsupported interleaving')
        return np.frombuffer(b,{5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']],a['count']*(3 if a['type']=='VEC3' else 1),v['byteOffset']+a.get('byteOffset',0)).copy()
    pos=array(prim['attributes']['POSITION']).reshape(-1,3)
    idx=array(prim['indices']).reshape(-1,3)
    # Exact triangles from the same converter. Do not cut unrelated panels by bounding box.
    return idx,pos[idx].reshape(-1,9).view('V36').ravel()
def split_lid(archive,source,run_core):
    for label in ('Trunk','Hood'):
        isolate(archive,source,run_core,label)

def isolate(archive,source,run_core,label):
    key=label.lower()
    j,b=glb(source)
    if any(x.get('name')==label for x in j['nodes']):return
    subset=source.with_suffix('.'+key+'.zip')
    with zipfile.ZipFile(archive) as z,zipfile.ZipFile(subset,'x') as sub:
        for name in z.namelist():
            k=name.lower().replace(chr(92),'/')
            if k.endswith('.carbin') or (('/'+key+'/') in k and k.endswith('.modelbin')):sub.writestr(name,z.read(name))
    lid=source.with_suffix('.'+key+'.glb')
    with zipfile.ZipFile(subset) as z:
        if not any(x.lower().endswith('.modelbin') for x in z.namelist()):return
    run_core(['forza-car',str(subset),'--out',str(lid)],'Isolate stock trunk assembly')
    doc,raw=glb(lid)
    keys=np.concatenate([triangles(doc,raw,m['primitives'][0])[1] for m in doc['meshes']])
    def reindex(prim,indices):
        a=copy.deepcopy(j['accessors'][prim['indices']]);a.update(bufferView=len(j['bufferViews']),count=int(indices.size),byteOffset=0)
        a.pop('min',None);a.pop('max',None)
        j['bufferViews'].append(dict(buffer=0,byteOffset=len(b),byteLength=indices.nbytes,target=34963))
        b.extend(indices.tobytes());b.extend(bytes(-len(b)%4))
        prim['indices']=len(j['accessors']);j['accessors'].append(a)
    count=0
    for node in list(j['nodes']):
        if node.get('name')!='Body':continue
        m=j['meshes'][node['mesh']];prim=m['primitives'][0]
        idx,t=triangles(j,b,prim)
        mask=np.isin(t,keys)
        if not mask.any():continue
        count+=int(mask.sum())
        if mask.all():
            node['name']=m['name']=label;continue
        new=copy.deepcopy(m);new['name']=label
        reindex(new['primitives'][0],idx[mask]);reindex(prim,idx[~mask])
        j['scenes'][0]['nodes'].append(len(j['nodes']))
        j['nodes'].append(dict(mesh=len(j['meshes']),name=label));j['meshes'].append(new)
    if count==0:return
    save(source,j,b)
