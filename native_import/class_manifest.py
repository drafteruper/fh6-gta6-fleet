"""Class manifest assembly for native_import. Layout follows Vice City Studio vicerpf addon.rs."""
from pathlib import Path
import struct
import mmh3
import numpy as np
from fit import require
from lamp_points import seal

MODEL,LOD,ROOT=0x06B510A2,0x35113883,0x70A06C31

def key(name):
    return mmh3.hash_bytes(name.lower().encode('ascii'))[:8]

def ref(block,offset):
    return ((offset<<20)|(block+1)).to_bytes(8,'little')

class Manifest:
    def __init__(self,data):
        require(data[:4]==b'PSIN','expected PSIN')
        end=int.from_bytes(data[4:8],'big')
        sizes=[]; self.types=[]; off=8
        while data[off+8:off+16]==b'\xaa'*8:
            kind,size=struct.unpack_from('<II',data,off)
            self.types.append(kind);sizes.append(size);off+=16
        off=(off+15)&~15
        self.header=data[:off];self.tail=data[end:];self.blocks=[]
        for size in sizes:
            require(off+size<=end,'truncated block')
            self.blocks.append(bytearray(data[off:off+size]))
            off=(off+size+15)&~15
        require(off==end and self.types.count(ROOT)==1,'unknown class layout')
        self.root=self.blocks[self.types.index(ROOT)]
        count,self.rb,self.ro=self.array(self.root,40,8)
        self.index={}
        for i in range(count):
            b,o=self.ptr(self.blocks[self.rb],self.ro+i*8,16)
            k=bytes(self.blocks[b][o+8:o+16])
            self.index.setdefault(k,{})[self.types[b]]=b,o

    def ptr(self,data,at,size):
        code=struct.unpack_from('<Q',data,at)[0]
        b,o=(code&0xfffff)-1,code>>20
        require(0<=b<len(self.blocks) and o+size<=len(self.blocks[b]),'reference outside class')
        return b,o

    def array(self,data,at,stride):
        n,c=struct.unpack_from('<II',data,at)
        require(0<n<=c,'empty or invalid array')
        return n,*self.ptr(data,at+8,n*stride)

    def append(self,b,data,align=8):
        buf=self.blocks[b]
        buf.extend(bytes(-len(buf)%align))
        at=len(buf);buf.extend(data)
        return at

    def add(self,models):
        # Retain every original record. Each added model owns its LOD holder.
        count,b,o=self.array(self.root,40,8)
        records=self.blocks[b][o:o+count*8]
        for model in models:
            new,like=model['name'],model['like']
            tag=key(new)
            if tag in self.index:continue
            src=self.index[key(like)]
            require(LOD in src,'donor has no LOD record')
            self.index[tag]={}
            for kind,size,align in [(MODEL,56,8),(LOD,176,16)]:
                if kind not in src:continue
                block,start=src[kind]
                rec=self.blocks[block][start:start+size]
                require(len(rec)==size,'short record')
                rec[8:16]=tag
                if kind==LOD:
                    h,x=self.ptr(rec,24,24)
                    holder=self.blocks[h][x:x+24]
                    n,t,off=self.array(holder,8,8)
                    names=self.blocks[t][off:off+n*8]
                    rename={key(like+s):key(new+s) for s in ('','_mid','_hi')}
                    for j in range(0,len(names),8):
                        old=bytes(names[j:j+8]);names[j:j+8]=rename.get(old,old)
                    holder[8:24]=struct.pack('<II',n,n)+ref(t,self.append(t,names))
                    rec[24:32]=ref(h,self.append(h,holder))
                pos=self.append(block,rec,align)
                self.index[tag][kind]=block,pos
                records.extend(ref(block,pos))
        if o+count*8==len(self.blocks[b]):self.blocks[b][o:]=records
        else:o=self.append(b,records)
        n=len(records)//8
        self.root[40:56]=struct.pack('<II',n,n)+ref(b,o)

    def points(self,name):
        b,o=self.index[key(name)][LOD]
        n,t,pos=self.array(self.blocks[b],o+112,16)
        require(self.types[t]==52,'unknown point type')
        return np.frombuffer(self.blocks[t],'<f4',4*n,pos).reshape(n,4).copy()

    def private(self,name,points):
        b,o=self.index[key(name)][LOD]
        old=self.points(name)
        require(points.shape==old.shape and np.array_equal(points[:,3],old[:,3]) and np.isfinite(points).all(),'bad fitted points')
        n,t,pos=self.array(self.blocks[b],o+112,16)
        start=self.append(t,points.astype('<f4').tobytes(),16)
        self.blocks[b][o+120:o+128]=ref(t,start)

    def encode(self):
        out=bytearray(self.header)
        for i,buf in enumerate(self.blocks):
            struct.pack_into('<I',out,12+i*16,len(buf))
            out.extend(buf);out.extend(bytes(-len(out)%16))
        struct.pack_into('>I',out,4,len(out));out.extend(self.tail)
        seal(out)
        return out

