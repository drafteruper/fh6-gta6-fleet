import struct,zipfile,sys
from pathlib import Path

import numpy as np
def read(b):
 n=struct.unpack_from('<I',b,16)[0]
 for i in range(n):
  rec=20+24*i
  if b[rec:rec+4]!=b'lekS':continue
  k=struct.unpack_from('<I',b,rec+12)[0]
  count=struct.unpack_from('<H',b,k)[0];k+=2
  arr=[]
  for j in range(count):
   ln=struct.unpack_from('<I',b,k)[0];k+=4
   name=b[k:k+ln].decode();k+=ln
   parent=struct.unpack_from('<h',b,k)[0];k+=6
   mat=np.frombuffer(b,'<f4',16,k).reshape(4,4);k+=64
   if parent>=0:mat=mat@arr[parent]
   arr.append(mat);yield name,mat[3,:3]

def locate(archive,report):
    with zipfile.ZipFile(archive) as z:
        paths=sorted((n for n in z.namelist() if n.lower().endswith('.modelbin') and 'scene/' in n.lower()),key=lambda n:('seatl_' not in n.lower(),'seat' not in n.lower(),'steering' not in n.lower(),len(n)))
        for path in paths[:10]:
            raw=dict(read(z.read(path)))
            if 'anchor_butt' in raw and 'boneSteeringWheelSpindle' in raw:break
        else:return {}
    fit=report['fit']
    offset=np.array(fit['to'])-np.array(fit['from'])
    def project(point):
        x,y,z=point
        a,b=-x,-z
        for i in range(report['orientation']['quarterTurns']%4):a,b=-b,a
        return (np.array([a,b,y])+offset)*1000
    driver=project(raw['anchor_butt'])
    steering=project(raw['boneSteeringWheelSpindle'])
    if abs(driver[0])<100 or abs(driver[0])>750 or abs(driver[1])>1300 or not 150<steering[2]-driver[2]<800:return {}
    if driver[0]>0:
        if steering[0]<100 or abs(driver[0]-steering[0])>170:
            raise ValueError('conflicting right-hand driver and steering anchors')
        report['right_hand_drive']=True
    dst={'seat_dside_f':driver.tolist(),'seat_pside_f':(driver*[-1,1,1]).tolist(),'steeringwheel':steering.tolist()}
    for code,side in [('LF','dside_f'),('RF','pside_f'),('LR','dside_r'),('RR','pside_r')]:
        key='boneDoor'+code
        if key in raw:
            pos=project(raw[key])
            if (pos[0]<0)==(code[0]=='L'):dst['door_'+side]=pos.tolist()
    if 'boneTrunk' in raw:
        pos=project(raw['boneTrunk']);pos[0]=0.0
        dst['boot']=pos.tolist()
    if 'boneHood' in raw:
        pos=project(raw['boneHood']);pos[0]=0.0
        dst['bonnet']=pos.tolist()
    return dst

