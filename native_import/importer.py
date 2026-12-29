"""Build unscaled add-ons, preserving the existing tunnel installation."""
import sys,json,argparse,csv,os,shutil,tempfile,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import fh6tunnel as tunnel
from fit import fit_package,require

CACHE=None

def build(spec,folder):
    name,donor=spec['model'],spec['donor']
    require(not tunnel.addon_problem(name,donor),f'invalid model name {name} for {donor}')
    require(donor.isalnum(),'invalid donor')
    work=folder/'work'/name
    work.mkdir(parents=True,exist_ok=False)
    tunnel.WORK=work
    orig=tunnel.run_core
    report={}
    def capture(args,what):
        if args[0]=='forza-car' and CACHE:
            cached=CACHE/'work'/name/'cars'/Path(args[-1]).name
            shutil.copyfile(cached,args[-1])
            return {}
        result=orig(args,what)
        if args[0]=='forza-car':
            from trunks import split_lid
            split_lid(Path(args[1]),Path(args[-1]),orig)
        if args[0]=='car-split':
            report.update(result)
            require(result['fit']['scale']==[1.,1.,1.] and result.get('modelWheels'),'missing source wheel anchors')
        return result
    old_plan=tunnel.build_plan
    keep=tunnel.keep_piece
    hidden_shocks=set()
    def keep_mechanics(piece):
        if piece['name'] in hidden_shocks:return False
        from exterior_checks import lid_support
        if spec.get('omit_lid_supports',True) and lid_support(piece['name']):
            return False
        if spec.get('omit_rear_lid_supports') and piece['name'] in {
                'strut_male_mesh_lr','strut_male_mesh_rr','strut_female_mesh_lr','strut_female_mesh_rr'}:
            return False
        return keep(piece)
    def plan(split,vehicle,scene):
        from lid_fit import recover
        recover(split,scene,work)
        from details import prepare
        prepare(split,scene,work/'detail',spec)
        from fleet_fit import recover_carbon
        from source_optics import bind, bumper_reflectors, split_stop_strip
        bind(split,scene,work/'detail',spec)
        bumper_reflectors(split,work/'detail',spec['donor'])
        split_stop_strip(split,scene,work/'detail',spec['donor'])
        recover_carbon(work,split,spec)
        if not any(x.get('on') in ('boot','boot_mesh') for x in split['parts']):
            require(spec.get('allow_static_lid',False),'donor lacks an opening trunk or lid was not separated')
            split['issues'].append('retained existing static lid')
        from source_plate import placement
        plate=split['anchors'].get('plate_r')
        if isinstance(plate,dict) and spec.get('source_plate',True) and 'plate_r' not in spec.get('anchor_mm',{}):
            result_plate=placement(tunnel.find_fh6_zip(spec['source']),split['fit'],plate['surface'])
            if result_plate:
                result_plate['center'][1]-=spec.get('plate_standoff_mm',9 if abs(result_plate['angle'])>14 else 0)
                split['source_plate']=result_plate
                split['anchors']['plate_r']=result_plate['center']
        from source_anchors import locate
        split['source_anchors']=locate(tunnel.find_fh6_zip(spec['source']),split)
        import steering
        steering.bind(split,scene)
        from lid_fit import bind_lids,line_panels
        if spec.get('popup'):
            import popup
            popup.bind(work,split,scene,tunnel.find_fh6_zip(spec['source']))
        # Isolate the popup islands before converting source lid names to donor joints.
        bind_lids(split,scene)
        line_panels(split,work/"parts")
        door_names={'door_'+side+'_'+end for side in ('dside','pside') for end in ('f','r')}
        if spec.get('require_four_doors') or door_names.issubset(split['source_anchors']):
            for finish in ('paint','glass'):
                mapped={part.get('on') for part in split['parts'] if part['finish']==finish}
                require(door_names.issubset(mapped),'four-door source needs separate front and rear '+finish+' joints on '+donor)
        if not split['source_anchors']:split['issues'].append('no source seating anchors')
        from exterior_checks import hood_intersections
        hidden_shocks.update(hood_intersections(split,scene))
        report.update(split)
        result,added,hidden=old_plan(split,vehicle,scene)
        looks={x['file']:x['look'] for x in split['parts'] if x.get('look')}
        for group in result['models']:
            for edit in group['edits']:
                for a in edit.get('add',[]):
                    if a['from'] in looks:a['look']=looks[a['from']]
        for a in added:
            if a['file'] in looks:a['finish']=looks[a['file']]
        if spec.get('fit_bonnet_options'):
            from lid_fit import fit_bonnet_options
            fit_bonnet_options(result, donor, split['lid_targets']['bonnet'])
        return result,added,hidden
    tunnel.keep_piece=keep_mechanics
    tunnel.build_plan=plan
    tunnel.run_core=capture
    try:
        tunnel.import_car(spec['source'],donor,'none',name=name,install=False)
    finally:tunnel.keep_piece=keep;tunnel.run_core=orig;tunnel.build_plan=old_plan
    flat=work/'flat'
    tunnel.flat_addon_models(work/'parts/build'/name,donor,flat)
    for suf in ('','_hi','_mid'):
        require((flat/(donor+suf+'.zft')).is_file(),'missing donor fragment '+suf)
    src=work/'unadjusted'
    tunnel.run_vicerpf(['mod','addon',str(tunnel.GAME),'--like',donor,'--name',name,'--models',str(flat),'-o',str(src)],'Write add-on')
    tunnel.run_vicerpf(['mod','init',str(src),'--name',name,'--game',str(tunnel.GAME)],'Write manifest')
    return src,report

def process(spec,src,report,folder):
    name=spec['model']
    target=folder/'packages'/name
    require(not tunnel.addon_problem(name,spec['donor']),'invalid name')
    require(json.loads((src/'vicerpf-mod.json').read_text())['name']==name,'wrong package')
    from ride_height import measure
    from exterior_checks import check_track
    spec=dict(spec)
    track=check_track(report,spec)
    report['ride_height']=measure(folder/'work'/name/'detail',report,spec)
    print('Ride height',name,report['ride_height'],flush=True)
    from wheel_check import align as check
    scene=json.loads(next((folder/'work'/name/'vehicles'/'pieces').glob('*.glb.json')).read_text())
    gaps=report['ride_height'].get('gap_mm')
    if gaps and 'drop_axles_mm' not in spec and spec.get('auto_ride',True) and max(gaps)<0 and min(gaps)<-30 and abs(gaps[0]-gaps[1])<10 and abs(gaps[2]-gaps[3])<10:
        spec['drop_axles_mm']=[min(50,round(10-max(gaps[j:j+2]))) for j in (0,2)]
    wheel_check=check(scene,folder/'work'/name/'detail',report,spec)
    track=check_track(report,spec)
    from cabin_check import check as check_cabin,hinge
    from details import read
    detail=folder/'work'/name/'detail'
    door_checks={}
    for key,anchor in report.get('source_anchors',{}).items():
        if not key.startswith('door_'):continue
        panels=[read(f)[1]['POSITION'][:,[0,2,1]]*[1000,-1000,1000] for f in detail.glob(key+'*paint.glb')]
        if not panels:continue
        import numpy as np
        proposed=hinge(np.vstack(panels),anchor)
        if proposed is not None:
            door_checks[key]=dict(source=anchor,side_pivot=proposed)
            if spec.get('side_hinge'):report['source_anchors'][key]=proposed
            else:report.setdefault('issues',[]).append(key+' check donor opening axis')
    if spec.get('side_hinge'):
        # Prevent one raised hinge remaining when only one side passed the
        # beltline test. Require a mirrored pair of painted door panels.
        for key,data in list(door_checks.items()):
            mate=key.replace('dside','pside') if 'dside' in key else key.replace('pside','dside')
            if mate in door_checks or mate not in report['source_anchors']:continue
            mirror=np.array(data['side_pivot'])*[-1,1,1]
            panels=[read(f)[1]['POSITION'][:,[0,2,1]]*[1000,-1000,1000] for f in detail.glob(mate+'*paint.glb')]
            if panels and np.linalg.norm(np.vstack(panels)-mirror,axis=1).min()<100:
                door_checks[mate]=dict(source=report['source_anchors'][mate],side_pivot=mirror.tolist())
                report['source_anchors'][mate]=mirror.tolist()
    from fleet_fit import seating
    seating(detail,report,spec)
    rig=fit_package(src,target,report,spec)
    cabin=check_cabin(detail,rig,report)
    for key,data in door_checks.items():
        data['used']=next(iter(rig.values())).get(key,[None])[-1]
    from metadata_group import normalize_optional
    meta,=target.rglob('vehicleinfo.zmt')
    data=bytearray(meta.read_bytes())
    normalized=normalize_optional(data)
    from drive_profile import apply
    handling=apply(data,name)
    if not handling:report["issues"].append("no verified drive profile")
    from road_wheels import patch
    road=patch(data,folder/'work'/name,spec)
    if road.get('partial') or road['status']!='matched':report['issues'].append('review missing wheel recipe slots')
    if handling or normalized or road.get('slots'):meta.write_bytes(data)
    log=folder/(name+'.check.txt')
    with log.open('w') as fp:
        subprocess.run([tunnel.VICERPF,'mod','check',tunnel.GAME,target],stdout=fp,stderr=subprocess.STDOUT,check=True)
    (folder/(name+'.json')).write_text(json.dumps(dict(config=spec,hidden_shock_visuals=report.get('hidden_shock_visuals'),animated_steering=report.get("animated_steering"),right_hand_drive=bool(report.get('right_hand_drive')),handling=handling,road_wheels=road,cabin_check=cabin,door_checks=door_checks,roof_material=report.get('roof_material'),metadata_normalized=normalized,swapped_lids=bool(report.get("swapped_lids")),lid_targets=report.get("lid_targets",{}),wheel_check=wheel_check,source_plate=report.get("source_plate"),track=track,ride_height=report['ride_height'],guides=report.get("guides"),source_anchors=report.get('source_anchors'),issues=sorted(set(report.get('issues',[]))),normal_repairs=report.get('normal_repairs'),rig=rig,fit=report['fit'],source=report['modelWheels'],donor=report['donorWheels']),indent=2))
    anchors=next(iter(rig.values()))
    wb=lambda field:round(sum(anchors['wheel_'+s][field][1]*k/2 for s,k in [('lf',1),('rf',1),('lr',-1),('rr',-1)]),1)
    return [name,spec['donor'],wb(1),wb(2),'1 / 1 / 1','pass',' | '.join(report['fit']['warnings'])]

