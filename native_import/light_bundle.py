"""Build one deployable package with a private point array for every imported car."""
import csv,json,shutil,subprocess
from pathlib import Path
import numpy as np
from class_manifest import Manifest,key,LOD
from fit import require
from fresh_lights import refit,normalize

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def combine(entries,dest,active=None):
    dest.mkdir(parents=True,exist_ok=False)
    files=set();adds={};builds=set()
    for name,(package,work) in entries.items():
        manifest=load(package/'vicerpf-mod.json')
        require(manifest['name']==name,'package name mismatch')
        builds.add(manifest['build'])
        for rel in manifest['files']:
            require(not Path(rel).is_absolute() and '..' not in Path(rel).parts,'invalid path')
            if active is not None and name not in active and rel.startswith('packs.rpf/'):continue
            src=package/rel;target=dest/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            if rel.endswith('.vcsadd'):
                item=load(src)
                require(len(item)==1,'unknown add-on layout')
                k=next(iter(item))
                adds.setdefault(rel,{}).setdefault(k,[]).extend(item[k])
            else:
                require(rel not in files,'duplicate file '+rel)
                shutil.copyfile(src,target)
            files.add(rel)
    require(len(builds)==1,'mixed game builds')
    for rel,obj in adds.items():(dest/rel).write_text(json.dumps(obj,indent=2))
    man=dict(name='cars20',description='Native vehicle imports with fitted lighting',version='1.0',build=builds.pop(),author='',files=sorted(files))
    (dest/'vicerpf-mod.json').write_text(json.dumps(man,indent=2))

def light_bundle(base,works,output,tool,game,stock=None):
    dst=output/'cars20'
    dst.mkdir(parents=True,exist_ok=False)
    man=load(base/'vicerpf-mod.json')
    rows=[];seen=set();classes={};diagnostics=[]
    from beam_fit import fit_beams
    beams={};highs={};optics={}
    fragments={p.name:p for p in base.rglob('*.zft')}
    cache=stock or output/'class-input'
    for i,rel in enumerate(man['files']):
        src=base/rel
        target=dst/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        if not rel.endswith('.zmt.vcsadd') or not rel.startswith('levels.rpf/'):
            shutil.copyfile(src,target)
            continue
        path=Path(rel[:-7])
        if stock is None:
            subprocess.run([tool,'extract',str(Path(game)/path.parent),'-p','*'+path.name,'-o',str(cache),'--json'],check=True)
        raw=(cache/path).read_bytes()
        cls=Manifest(raw)
        models=load(src)['models']
        pairs={m['name']:m['like'] for m in models if m['name'] in works}
        require(pairs and not set(pairs)&seen,'duplicate or missing vehicle class')
        require(all(key(n) not in cls.index for n in pairs),'would overwrite a stock vehicle')
        cls.add(models)
        originals={n:cls.points(n) for n in pairs}
        expected={}
        for n,donor in pairs.items():
            require(np.array_equal(originals[n],cls.points(donor)),'wrong source')
            baseline=normalize(cls,n,originals[n],works[n]/n/'detail')
            pts=baseline.copy()
            work=works[n]
            methods=refit(cls,n,pts,work/n,diagnostics)
            from source_plate import align_lamps
            from fit import Rig
            model_file=fragments[n+'.zft']

            rig=Rig(bytearray(model_file.read_bytes()))
            from beam_fit import align_popup_emitters
            if align_popup_emitters(rig,work/n/'detail',pts,cls,n):
                methods+=', articulated lamp pair'
            if align_lamps(n,work/n,pts,baseline,rig):
                methods+=', source plate'
            changed=np.any(pts!=baseline,axis=1)
            require(changed.any(),'no lights fitted: '+n)
            from fresh_lights import lampmap,roles
            highs[n]={roles[h]:pts[i,:3].astype(float)*1000 for i,(h,k,*_) in lampmap(cls,n).items()
                      if k==1 and roles.get(h) in ('headlight_hi_l','headlight_hi_r')}
            optics[n]={roles[h]:pts[i:i+k,:3].astype(float)*1000
                       for i,(h,k,*_) in lampmap(cls,n).items() if h in roles}
            cls.private(n,pts)
            expected[n]=pts
            rows.append([n,donor,path.name,len(pts),int(changed.sum()),methods])
            seen.add(n)
        data=cls.encode()
        reread=Manifest(data)
        for n,donor in pairs.items():
            require(np.array_equal(reread.points(n),expected[n]),'point round trip: '+n)
            require(np.array_equal(reread.points(donor),originals[n]),'donor altered: '+donor)
        classes[str(path)]=list(pairs)
        (dst/path).write_bytes(data)
        man['files'][i]=path.as_posix()
    from optical_profile import fit_metadata
    for rel in man['files']:
        if rel.endswith('/vehicleinfo.zmt'):
            name=Path(rel).parent.name
            if name in optics:
                fit_metadata(dst/rel,name,optics[name])
    # Update the final copies after all fragment and class records have been emitted.
    for n,work in works.items():
        files=[dst/fragments[n+suffix+'.zft'].relative_to(base) for suffix in ('','_hi','_mid')]
        beams[n]=fit_beams(files,work/n/'detail',highs[n],optics[n])
        from optical_profile import GLARE, synchronize_lamps
        prefixes=()
        if n in GLARE or n=='viper_acr':
            prefixes=('headlight_', 'headlight_hi_')
        if n in ('ferrari_f8','lex_lfa'):
            prefixes+=('taillight_', 'brakelight_')
        if prefixes:
            data=bytearray(files[0].read_bytes())
            moved=synchronize_lamps(data,prefixes)
            if moved:
                files[0].write_bytes(data)
                print('Synchronized rest pose',n,len(moved),flush=True)
    (output/'beam-fit.json').write_text(json.dumps(beams,indent=2))
    require(seen==set(works),'missing lamps '+str(set(works)-seen))
    (dst/'vicerpf-mod.json').write_text(json.dumps(man,indent=2))
    with (output/'lens-check.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=['model','lamp','count','method','verified','unique','paths','rings','reason','review','oblique','emitter','refitted','unresolved'])
        writer.writeheader()
        writer.writerows(diagnostics)
    with (output/'lighting.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['model','donor','class','points','adjusted','method']);writer.writerows(sorted(rows))
    print('Lighting:',len(seen),'cars,',sum(r[4] for r in rows),'fitted points;',dst,flush=True)
    with (output/'lighting-check.log').open('w') as stream:
        subprocess.run([tool,'mod','check',game,dst],stdout=stream,stderr=subprocess.STDOUT,check=True)

def assemble(folder,specs,tool,game,extend=None,active=None):
    entries={}
    if extend:
        for name,(package,work) in load(extend/'lighting-inputs.json').items():
            entries[name]=(Path(package),Path(work))
    for spec in specs:
        name=spec['model']
        entries[name]=((folder/'packages'/name).resolve(),(folder/'work').resolve())
    require(active is None or set(active)<=set(entries),'unknown active model')
    (folder/'lighting-inputs.json').write_text(json.dumps(entries,default=str,indent=2))
    combine(entries,folder/'unlit',active)
    light_bundle(folder/'unlit',{n:w for n,(pkg,w) in entries.items()},folder,tool,game)

