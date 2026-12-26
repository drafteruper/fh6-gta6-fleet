from fit import require,Rig
import struct
import numpy as np

def fix_mount(data):
    """Detach the final, contiguous bumper subtree from the drafter lid."""
    r=Rig(data)
    expected=['boot','boot_breakin','boot_latch','mod_spoiler_attach','plate_r','platelight','platelight_glass','platelight1','platelight1_glass','reversinglight_m','reversinglight_m_glass','reversinglight_m1','reversinglight_m1_glass','taillight_m','taillight_m_glass']
    require(r.names[18:33]==expected and r.names[0]=='chassis','unknown bumper layout')
    require(r.parents[18:33]==[0,18,18,18,18,18,23,18,25,18,27,18,29,18,31] and r.parents[33]==0,'unexpected bumper parent')
    require(np.allclose(r.world[18,:3,:3],np.eye(3)) and np.allclose(r.world[0],np.eye(4)),'nonstandard hinge')
    parents=np.asarray(r.parents,dtype='<i2').tobytes()
    require(data.count(parents)==1,'parent table mismatch')
    table=data.index(parents)
    def replace(i,offset,old,new):
        ix=r.base+80*i+offset
        require(struct.unpack_from('<h',data,ix)[0]==old,'unexpected sibling link')
        struct.pack_into('<h',data,ix,new)
    replace(18,68,33,22);replace(18,78,33,22)
    replace(21,68,22,-1);replace(31,68,-1,33)
    for i in (22,23,25,27,29,31):
        replace(i,70,18,0)
        struct.pack_into('<h',data,table+2*i,0)
        r.loc[i,3,:3]=r.world[i,3,:3]
        struct.pack_into('<3f',data,r.base+80*i+16,*r.world[i,3,:3])
    after=Rig(data)
    require(np.allclose(after.world,r.world,atol=1e-6),'closed pose changed')
    require(data[table:table+len(parents)]==np.asarray(after.parents,dtype='<i2').tobytes(),'parent mismatch')
    for i in range(22,33):
        j=i
        while j>0:
            require(j!=18,'lamp or plate still moves')
            j=after.parents[j]
