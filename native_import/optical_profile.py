"""Pairwise optical adjustments in millimetres for measured lamp layouts."""
import numpy as np

def fit_optics(name, lamps):
    # Preserve the center stop channel and the inner endpoints on split lamps.
    for side in 'lr':
        if name in ('wrx_sti','viper_acr'):
            low=lamps.get('headlight_'+side)
            high=lamps.get('headlight_hi_'+side)
            if low is not None and len(low)<=2:low[:,1] += .021
            if name=='wrx_sti' and high is not None and len(high)==1:high[:,1] += .037
        tail = lamps.get('taillight_'+side)
        brake = lamps.get('brakelight_'+side)
        if tail is None or brake is None:
            continue
        if name in ('lex_lfa','countach') and len(tail)==42 and len(brake)==24:
            # Retain the wraparound shape while exposing the guides.
            tail[:,1] -= .015 if name=='lex_lfa' else .007
            brake[:,1] -= .016 if name=='lex_lfa' else .008
        if name=='contgt' and len(brake)==24:
            brake[:,1] += .011
        if name in ('gt500','cam_zl1') and len(tail)==42:
            tail[:,1] -= .009
        if name in ('supra_gr','gr86') and len(brake)==24:
            # Bring the curved returns clear of the tinted outer lens.
            tail[:,1] -= .014
            brake[:,1] -= .012
        elif name=='nsx_type_s' and len(tail)==112:
            tail[:,1] -= .015



# Native 64-byte lamp records. Only replace recognized paired profiles
# in the loose addon. The stock light definitions remain untouched.
FRONT = bytes.fromhex('acc1f492629d9f2c')
REAR = bytes.fromhex('2bc5cfb1567c464a')
COMPACT = bytes.fromhex('1d9706c7')
PROFILES = {bytes.fromhex(k) for k in ('a0e95788','ba101731','800c8b6a','9a83b6e2')}
GLARE = frozenset('evo8_mr avent hur_evo amg_one ferrari_f8 gtr97'.split())


def records(data, signature):
    i = data.find(signature)
    while i >= 0:
        off = i-48
        if off>=0 and off%16==0 and off+64<=len(data):
            a=np.frombuffer(data,'<f4',12,off).reshape(3,4)
            if (np.isfinite(a).all() and a[0,0]==a[0,3] and
                    np.allclose(np.linalg.norm(a[1:,:3],axis=1),1.,atol=.02)):
                yield off,a[0,:3].copy()*1000,bytes(data[i+8:i+12])
        i=data.find(signature,i+8)


def fit_metadata(path, name, lamps):
    if name not in GLARE and name not in ('lex_lfa','nsx_type_s','supra_gr'):
        return
    data=bytearray(path.read_bytes())
    count=0
    for signature in (FRONT,REAR):
        if signature==FRONT and name not in GLARE:continue
        if signature==REAR and name not in ('ferrari_f8','lex_lfa','nsx_type_s','supra_gr'):continue
        pairs=list(records(data,signature))
        for off,p,tag in pairs:
            if abs(p[0])<240 or abs(p[1])<1000:continue
            if not any(t==tag and max(abs(q-p*[-1,1,1]))<40 for _,q,t in pairs):continue
            if signature==FRONT and tag in PROFILES and p[1]>0:
                data[off+56:off+60]=COMPACT
                if name in ('amg_one','ferrari_f8','gtr97','hur_evo'):
                    # Keep both axes orthogonal and preserve the duplicated
                    # X component of each packed direction.
                    axes=np.frombuffer(data,'<f4',8,off+16).reshape(2,4)
                    if axes[0,1]>.99 and axes[1,2]>.99:
                        c,s=np.cos(np.deg2rad(1.2)),np.sin(np.deg2rad(1.2))
                        axes[:,1:3]=axes[:,1:3]@np.array([[c,-s],[s,c]])
                count+=1
            if signature==REAR and p[1]<0:
                a=lamps.get('taillight_'+('l' if p[0]<0 else 'r'))
                if a is None or len(a)<4:continue
                goal=np.median(a,axis=0)
                goal[1]+=21 if name=='ferrari_f8' else 26
                if np.max(abs(goal-p))>420 or goal[0]*p[0]<=0:continue
                np.frombuffer(data,'<f4',4,off)[:]=goal[[0,1,2,0]]/1000
                count+=1
    if count:
        path.write_bytes(data)
        print('Lamp profile',name,count,flush=True)


def synchronize_lamps(data, prefixes):
    """Match the secondary rest translations to the fitted base skeleton."""
    import struct
    from fit import Rig, require
    rig = Rig(data)
    limit = struct.unpack_from('<Q', data, len(data)-8)[0]

    def pointer(offset, size):
        address = struct.unpack_from('<Q',data,offset)[0] - 0x50000000
        require(0 < address <= limit-size, 'invalid lamp pose pointer')
        return address

    n = len(rig.names)
    desc = pointer(160, 48)
    require(struct.unpack_from('<II',data,desc)==(675,n) and
            struct.unpack_from('<HH',data,desc+40)==(n,n), 'unexpected lamp pose layout')
    base = pointer(desc+32,48*n)
    rest = np.ndarray((n,3),dtype='<f4',buffer=data,offset=base+16,strides=(48,4))
    require(np.isfinite(rest).all(), 'invalid rest positions')
    changed = []
    for prefix in prefixes:
        pair = [prefix+s for s in 'lr']
        if not all(k in rig.names for k in pair):
            continue
        indices = [rig.index(k) for k in pair]
        goal = rig.world[indices,3,:3]
        old = rest[indices]
        if (np.max(abs(goal-old))>.42 or not np.all(goal[:,1]*old[:,1]>1.)
                or not np.all(goal[:,0]*old[:,0]>0)
                or np.max(abs(goal[0]*[-1,1,1]-goal[1]))>.055):
            continue
        if np.max(abs(goal-old))<.001:
            continue
        for i in indices:
            delta = rig.world[i,3,:3]-rest[i]
            for j,parent in enumerate(rig.parents):
                if parent==i and rig.names[j]==rig.names[i]+'_glass':
                    # Only synchronize a glass child that followed its lamp.
                    if np.max(abs(rig.world[j,3,:3]-rest[j]-delta))<.001:
                        rest[j]=rig.world[j,3,:3]
            rest[i]=rig.world[i,3,:3]
            changed.append(rig.names[i])
    return changed
