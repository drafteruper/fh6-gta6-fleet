"""Normalize the optional four-entry vehicle metadata group in add-on copies."""
import struct
def normalize_optional(b):
    if b[16:20]!=b'0DRP':raise ValueError('unexpected metadata format')
    def ptr(off):
        address=struct.unpack_from('<Q',b,off)[0]-0x50000000
        if not 0<=address<len(b):raise ValueError('bad metadata pointer')
        return address
    table=ptr(56)
    regions=[(struct.unpack_from('<II',b,o),ptr(o+8)) for o in range(table,table+16*struct.unpack_from('<H',b,76)[0],16)]
    root,=[pos for (ty,size),pos in regions if ty==0xe59aa857 and size==1152]
    off=root+196
    empty=struct.pack('<II',0x3adb3357,0x3adb3357)+bytes(20)
    if b[off:off+28]==empty:return False
    _,tag,pad,ref,length,capacity,end=struct.unpack_from('<IIIQHHI',b,off)
    if (tag,pad,length,capacity,end)!=(0xbc96a7e5,0,4,4,0) or not 1<=ref<=len(regions):return False
    kind,pos=regions[ref-1]
    if kind!=(256,16) or struct.unpack_from('<4I',b,pos)!=(2,3,4,5):return False
    b[off:off+28]=empty
    return True
