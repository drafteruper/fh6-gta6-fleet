"""Select the handling preset on the add-on's vehicle record. Never change global handling."""
import json,struct
from pathlib import Path
from road_wheels import blocks

def key(name):
    h=0
    for c in name.encode('ascii'):
        h=(h+c)*1025&0xffffffff
        h^=h>>6
    h=h*9&0xffffffff
    return (h^(h>>11))*32769&0xffffffff

def apply(data,model):
    settings=json.loads(Path(__file__).with_name('drive_profiles.json').read_text()).get(model)
    if not settings:return None
    x,y=settings['bias'],settings['axle']
    drive='RWD' if x==y==0 else 'FWD' if x==y==1 else 'AWD' if 0<x<1 and y==.5 else None
    if not drive or drive!=settings['drive']:raise ValueError('Drive mismatch '+model)
    if data[16:20]!=b'0DRP':raise ValueError('Unexpected vehicleinfo')
    root,=[o for t,l,o in blocks(data) if t==0xe59aa857 and l==1152]
    start=struct.unpack_from('<I',data,40)[0]-0x50000000
    count=struct.unpack_from('<H',data,72)[0]
    schema,=[j for j in range(start,start+32*count,32) if struct.unpack_from('<I',data,j)[0]==0xe59aa857]
    fields=struct.unpack_from('<I',data,schema+16)[0]-0x50000000
    total=struct.unpack_from('<H',data,schema+30)[0]
    if not any(struct.unpack_from('<II',data,j)==(key('handlingId'),172) for j in range(fields,fields+16*total,16)):
        raise ValueError('Unknown handling field')
    old=struct.unpack_from('<I',data,root+172)[0]
    target=key(settings['profile'])
    if old not in (target,key(settings['old'])):raise ValueError('Unexpected original preset '+model)
    struct.pack_into('<I',data,root+172,target)
    return settings['profile']

