import sys,json,csv
from pathlib import Path
sys.path.insert(0,'native_import')
from fit import Rig
import numpy as np
z=Path(sys.argv[1])
beams=json.loads((z/'beam-fit.json').read_text())
lights=list(csv.DictReader((z/'lens-check.csv').open()))
expected=[r['model'] for r in json.loads(Path('native_import/fleet-50.json').read_text())]
from road_wheels import recipes
wheel_names={int(k,16):v for k,v in json.loads(Path('native_import/road_wheels.json').read_text())['models'].items()}
wheel_rows=[]
rows=[]
for n in (z/'garage-active.txt').read_text().splitlines():
 r=json.loads((z/(n+'.json')).read_text())
 wb=sum(w['centre'][1]*k for w,k in zip(r['source'],[500,500,-500,-500]))
 b=beams.get(n,{})
 err={};diff=[]
 for rel,targets in r['rig'].items():
  rig=Rig(bytearray((z/'cars20'/rel).read_bytes()))
  for j,(_,old,goal) in targets.items():
   if j in b:goal=b[j][-1]
   delta=np.linalg.norm(rig.position(j)-goal)
   if delta>1:err[j]=round(float(delta),1)
  diff.append(round(float(sum(rig.position('wheel_'+j)[1]*k for j,k in zip(['lf','rf','lr','rr'],[.5,.5,-.5,-.5]))-wb),2))
  if r['right_hand_drive']:assert rig.position('seat_dside_f')[0]>0 and rig.position('steeringwheel')[0]>0
 l=[x for x in lights if x['model']==n]
 w=r['wheel_check']
 road=r['road_wheels']
 if 'completed' in road:
  # Re-read deployed recipes, including non-default trims, independently of the fit report.
  info=z/'cars20/packs.rpf/packs/base/data/vehicles/vehicle_metadata.rpf'/n/'vehicleinfo.zmt'
  actual=list(recipes(info.read_bytes()))
  wanted=sorted([road['rim'],road['tyre']])
  if len(actual)!=road['recipes'] or not actual or any(sorted(wheel_names[v] for v in row.values() if v in wheel_names)!=wanted for row in actual):
   raise SystemExit(n+' has missing or mismatched trim wheels')
  if any(x.get('overhang_mm',0)>8 for x in w.values()):
   raise SystemExit(n+' tire outside fender, inspect wheel_check')
  wheel_rows.append(dict(model=n,rim=road['rim'],tyre=road['tyre'],trims=len(actual),repaired=road['completed'],
                         **{key:val.get('overhang_mm') for key,val in w.items()}))
 seat=r['cabin_check'].get('seat_dside_f',{})
 # Static rig agreement can hide a donor animation that resets the seat.
 displacement=seat.get('donor_delta_y_mm')
 if displacement is not None and abs(displacement)>450:
  print('Check seated driver in game',n,'donor fore-aft difference (mm)',displacement)

 rows.append(dict(model=n,variants=len(diff),wheelbase_error_mm=max(diff,key=abs),joint_delta_mm=str(err) if err else '',RHD=r['right_hand_drive'],headroom_mm=seat.get('fitted_mm'),donor_delta_y_mm=displacement,reach_mm=seat.get('wheel_reach_mm'),plate_source=bool(r['source_plate']),rim=r['road_wheels'].get('status'),arch=' / '.join(str(x.get('overhang_mm')) for x in w.values()),wheel_flags=', '.join(sorted(set(a for x in w.values() for a in x['review']))),lamp_groups=len(l),unresolved=sum(int(x['unresolved']) for x in l),beam=b.get('review',''),notes=' | '.join(r['issues'])))
if wheel_rows:
 with (z/'wheel-audit.csv').open('w',newline='') as fp:
  writer=csv.DictWriter(fp,fieldnames=list(wheel_rows[0]))
  writer.writeheader()
  writer.writerows(wheel_rows)
 print('Wheel recipes checked:',sum(row['trims'] for row in wheel_rows))
with (z/'fleet-audit.csv').open('w',newline='') as f:
 out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
for k in ['variants','wheelbase_error_mm','joint_delta_mm','RHD','plate_source','rim','wheel_flags','unresolved','beam']:
 from collections import Counter
 print(k,Counter(str(x[k]) for x in rows).most_common(4))
print([x['model'] for x in rows if x['joint_delta_mm'] or abs(x['wheelbase_error_mm'])>1 or not x['lamp_groups']])
if [r["model"] for r in rows]!=expected or len(set(x['model'] for x in rows))!=len(expected) or any(x['variants']!=3 or abs(x['wheelbase_error_mm'])>1 or x['joint_delta_mm'] or not x['lamp_groups'] or x['unresolved'] for x in rows):
 raise SystemExit('Fleet validation failed. See fleet-audit.csv')
