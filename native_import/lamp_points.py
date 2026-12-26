"""Create private vehicle effect arrays from the current merged class manifest.
Run against a decoded add-on manifest, never the base game. Output is a new file.
"""
from pathlib import Path
import struct
import numpy as np
from details import read
from fit import require

def seal(data):
    # PSIN file checksum, per Vice City Studio's vicerpf pso.rs
    require(data[-20:-16]==b'CHKS','missing checksum')
    data[-12:-4]=bytes(8)
    h=0x3fac7125
    for c in memoryview(data).cast('b'):
        h=((h+c)*1025)&0xffffffff
        h^=h>>6
    h=(h*9)&0xffffffff
    h^=h>>11
    struct.pack_into('>II',data,len(data)-12,len(data),(h*32769)&0xffffffff)

def retarget(name,points,work):
    xyz=points[:,:3].astype(float)*1000
    original=xyz.copy()
    def guide(side,front):
        file=work/name/'detail'/(('headlight_' if front else 'taillight_')+('r' if side>0 else 'l')+'_guide.glb')
        _,attrs,_=read(file)
        return attrs['POSITION'][:,[0,2,1]]*[1000,-1000,1000]
    def seat(indices,side,front,x,z,depth):
        lens=guide(side,front)
        for i,u,h in zip(indices,x,z,strict=True):
            dist=np.hypot(lens[:,0]-u,lens[:,2]-h)
            require(dist.min()<28,'outside guide')
            xyz[i]=lens[dist.argmin()]+[0,-depth if front else depth,0]
    if name=='gtr_r35':
        require(np.ptp(xyz[14:262,0])>1190 and np.all(xyz[14:262,1]<-2100),'unexpected center bar')
        # The lower horizontal brake rows protrude beyond the outer lenses.
        brake=xyz[360:370]
        require(np.all(abs(brake[:,2]-314)<1) and np.all(abs(brake[:,0])>610)
                and np.all(brake[:,1]<-2050),'unrecognized brake rows')
        upper=np.r_[371:376,440:445]
        require(np.all(abs(xyz[upper,2]-331)<1) and np.all(abs(xyz[upper,0])>610)
                and np.all(xyz[upper,1]<-2040),'unrecognized upper lamp rows')
        brake[:,1]+=300
        xyz[upper,1]+=300
        for side in [-1,1]:
            left=side<0
            # Map both sections of the red bar to separate circular lamps.
            for start,count,x,z,r in [(14 if left else 138,124,478,314,55),(449 if left else 376,64,685,335,70)]:
                angle=np.arange(count)*2*np.pi/count
                seat(range(start,start+count),side,False,-1.93+side*(x+r*np.cos(angle)),z+r*np.sin(angle),38)
            start=517 if left else 572
            require(np.all(xyz[start:start+51,1]>1800),'unexpected marker')
            # Recess amber marker points inside body, preserving projected headlamp data.
            xyz[start:start+51,1]-=340
            xyz[start:start+51,0]*=.80
            for start in ([513,515] if left else [568,570]):
                seat([start,start+1],side,True,[641*side-2]*2,[139,144],18)
            start=0 if left else 6
            xyz[start:start+6]=np.column_stack([side*478-2+np.linspace(-13,13,6),np.full(6,-2125),np.full(6,314)])
    else:
        require(name=='gr86' and np.ptp(xyz[24:28,0])>170 and np.all(xyz[24:28,1]<-2000),'unexpected brake strip')
        for side in [-1,1]:
            seat([16,17,18,19] if side<0 else [7,8,10,9],side,True,
                 np.array([655,535,535,655])*side-8,[183,150,154,187],22)
            seat([11,12,13,14,15] if side<0 else [2,3,6,5,4],side,False,
                 np.array([663,600,665,615,517])*side-8,[340,367,301,279,274],24)
        xyz[24:28,1]+=155
    changed=np.any(xyz!=original,axis=1)
    points[changed,:3]=xyz[changed]/1000
    return int(changed.sum())

def build(src,dst,work):
    data=bytearray(src.read_bytes())
    orig=data[:];seal(data)
    require(data==orig and data[:4]==b'PSIN','invalid input')
    end=struct.unpack_from('>I',data,4)[0]
    blocks=[];o=8
    while data[o+8:o+16]==b'\xaa'*8:
        blocks.append(struct.unpack_from('<II',data,o));o+=16
    start=(o+15)&~15
    ranges=[]
    for kind,length in blocks:
        ranges.append((start,start+length))
        start=(start+length+15)&~15
    require(start==end and blocks[12][0]==52 and blocks[3][0]==0x35113883,'unsupported class layout')
    lo,hi=ranges[12];extra=bytearray()
    for name,key,count in [('gtr_r35','f4bbfc34415c19b7',623),('gr86','8a1b8afcb077d8d4',30)]:
        records=[j for j in range(ranges[3][0]+8,ranges[3][1],176) if data[j:j+8]==bytes.fromhex(key)]
        require(len(records)==1,'missing or duplicated car')
        j=records[0]+104
        size,cap,ref=struct.unpack_from('<IIQ',data,j)
        require(size==cap==count and ref&0xfffff==13 and data.count(data[j:j+16])>=2,'expected shared table')
        offset=lo+(ref>>20)
        require(offset+count*16<=hi,'invalid point span')
        v=np.frombuffer(data,'<f4',count*4,offset).reshape(-1,4).copy()
        changed=retarget(name,v,work)
        require(np.isfinite(v).all(),'invalid coordinates')
        struct.pack_into('<Q',data,j+8,((hi-lo+len(extra))<<20)|13)
        extra.extend(v.tobytes())
        print(name,changed,'of',count,'points adjusted')
    data[hi:hi]=extra
    struct.pack_into('<I',data,12+12*16,hi-lo+len(extra))
    struct.pack_into('>I',data,4,end+len(extra))
    seal(data)
    with dst.open('xb') as stream:stream.write(data)

if __name__=='__main__':
    import sys
    build(*map(Path,sys.argv[1:]))

