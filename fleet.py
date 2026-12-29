"""Windows single-player builder. All generated files stay outside this checkout."""
import argparse, hashlib, json, os, shutil, struct, subprocess, sys, tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
def run(*cmd):
    subprocess.run(list(map(str, cmd)), check=True)
def check(ok, message):
    if not ok:
        raise SystemExit(message)
def dependency(folder, repo, commit, patch):
    if not folder.exists():
        run('git','-c','core.autocrlf=false','clone','--no-checkout','--filter=blob:none',
            'https://github.com/'+repo+'.git',folder)
        run('git','-C',folder,'checkout','--detach',commit)
        run('git','-C',folder,'apply',root/patch)
    head=subprocess.check_output(['git','-C',folder,'rev-parse','HEAD'],text=True).strip()
    check(head==commit,'Wrong tool revision. Choose a fresh work folder.')
    run('git','-C',folder,'apply','--reverse','--check',root/patch)
def capacity(game,tool,dest):
    with tempfile.TemporaryDirectory(dir=dest.parent) as d:
        run(tool,'extract',game/'data.rpf','-p','*gameconfig.zmt','-o',d,'--json')
        stock,=Path(d).rglob('gameconfig.zmt')
        data=bytearray(stock.read_bytes())
    check(hashlib.sha256(data).hexdigest()=='faa598ed0258f1e3e1dc05dd60286b921d79994578916ffedfac813ab9f6e000'
          and struct.unpack_from('<I',data,44420)==(350,), 'Unsupported gameconfig. Stopped before installation.')
    struct.pack_into('<I',data,44420,350+len(json.loads(Path("native_import/fleet-50.json").read_text())))
    rel='data.rpf/data/gameconfig.zmt'
    (dest/rel).parent.mkdir(parents=True,exist_ok=True)
    (dest/rel).write_bytes(data)
    (dest/'vicerpf-mod.json').write_text(json.dumps(dict(author='',build='1.0.2.1',description='',files=[rel],name='vehiclecapacity',version='1.0')))
    run(tool,'mod','check',game,dest)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['check','build','install'])
    for arg in ('cars','game','larp','work'):
        a.add_argument('--'+arg,type=Path,required=True)
    args=a.parse_args()
    cars,game,larp,w=[getattr(args,k).resolve() for k in ('cars','game','larp','work')]
    check(not any(w.is_relative_to(x) for x in [root,cars,game,larp]),'Use a separate work folder.')
    mods=larp/'mods'
    tools=Path(os.environ['LOCALAPPDATA'])/'Programs/Vice City Studio/tools'
    portable=os.environ.get('FLEET_TOOLS')
    if portable: tools=Path(portable)
    for f in [game/'data.rpf',game/'levels.rpf',tools/'gta6ts-core.exe',tools/'vicerpf_mods.dll']:
        check(f.is_file(),f'Missing {f}')
    check(mods.is_dir(),'Expected a working LarpCity mods directory.')
    rows=json.loads(Path('native_import/fleet-50.json').read_text())
    catalog=Path('garage-catalog.tsv').read_text(encoding='utf-8-sig').splitlines()
    check(len(rows)==len(catalog)==len({r["model"] for r in rows})>0 and {r['model'] for r in rows}=={line.split('\t')[0] for line in catalog},'Catalog mismatch')
    vcs=w/'studio'
    menu=w/'menu'
    tool=vcs/'third_party/vicerpf/target/release/vicerpf.exe'
    asi=w/'compiled/Release/VImenu.asi'
    if portable:
        tool=tools/'vicerpf.exe'
        asi=tools/'VImenu.asi'
        check(tool.is_file() and asi.is_file(),'Incomplete release tools')
    build=w/'fleet'
    os.environ.update(FH6_CARS=str(cars),GTA_GAME=str(game),LARP_ROOT=str(larp),FLEET_VICERPF=str(tool),
                      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    import fh6tunnel
    for row in rows:
        fh6tunnel.find_fh6_zip(row['source'])
    print(f'Found all {len(rows)} source archives.')
    if args.action=='check':return
    check('larp.exe' not in subprocess.check_output(['tasklist','/fo','csv'],text=True,errors='replace').lower(),'Close LarpCity first.')
    w.mkdir(parents=True,exist_ok=True)
    cap=w/'vehiclecapacity'
    if args.action=='build':
        check(not build.exists(),'Use a fresh work folder for a new build.')
        if not portable:
            dependency(menu,'PEVsufferer/VImenu','4f437aac41410edbe94366ac04524a43cccafa45','garage.patch')
            run('cmake','-S',menu,'-B',w/'compiled','-G','Visual Studio 17 2022','-A','x64')
            run('cmake','--build',w/'compiled','--config','Release','--target','VImenu')
            check(asi.is_file(),'Garage compilation failed')
            dependency(vcs,'DVS-code/Vice-City-Studio','4547f6f9949770db4bb69e2ff402519cf293ab48','addon.patch')
            run('cargo','build','--release','--locked','--bin','vicerpf','--manifest-path',vcs/'third_party/vicerpf/Cargo.toml')
        capacity(game,tool,cap)
        run(sys.executable,'-B','native_import/rebuild_fleet.py',build)
        run(sys.executable,'-B','gallery.py',build,w/'garage-cards.rgba')
    sys.path.insert(0,str(root/'native_import'))
    from versioning import verify
    verify(build)
    run(sys.executable,'-B','fleet_verify.py',build)
    check((w/'garage-cards.rgba').stat().st_size==len(rows)*320*144*4 and asi.is_file(),'Incomplete garage')
    if args.action=='build':
        print('Verified build. Run install to deploy.')
        return
    check('larp.exe' not in subprocess.check_output(['tasklist','/fo','csv'],text=True,errors='replace').lower(),'Close LarpCity before deployment')
    capacity(game,tool,cap)
    run(tool,'mod','check',game,build/'cars20')
    ui=Path(os.environ['LOCALAPPDATA'])/'ViceSuite/VImenu'
    mapping=build/'garage-rear-engine.txt'
    mapping.write_text(''.join(row['model']+'\n' for row in rows if json.loads((build/(row['model']+'.json')).read_text()).get('swapped_lids')),encoding='ascii')
    targets={mapping:ui/mapping.name,asi:mods/'VImenu.asi',build/'garage-active.txt':ui/'garage-active.txt',w/'garage-cards.rgba':ui/'garage-cards.rgba'}
    for name in ['garage-catalog.tsv','garage-drive.txt','garage-performance.txt','garage-ratings.txt']:
        targets[root/name]=ui/name
    if not (mods/'vicerpf_mods.dll').exists():
        targets[tools/'vicerpf_mods.dll']=mods/'vicerpf_mods.dll'
    backup=Path(tempfile.mkdtemp(prefix='previous-ui-',dir=w))
    for dst in targets.values():
        if dst.exists():shutil.copy2(dst,backup/dst.name)
    for pkg in [cap,build/'cars20']:
        run(tool,'mod','install',game,pkg,'--mods',mods)
    ui.mkdir(parents=True,exist_ok=True)
    for src,dst in targets.items():shutil.copy2(src,dst)
    print('Installed. Previous UI files:',backup)
if __name__=='__main__':
    main()
