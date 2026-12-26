"""Fetch verified runtime components into the user's local work area only."""
import sys, hashlib, io, json, os, shutil, urllib.request, zipfile
from pathlib import Path
folder=Path(os.environ['FLEET_CACHE'])
tools=Path(os.environ['FLEET_TOOLS'])
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def get(filename,url,sha):
    dst=folder/filename
    if dst.exists() and digest(dst)==sha:return dst
    print("Downloading",filename,flush=True)
    tmp=dst.with_suffix('.partial')
    with urllib.request.urlopen(url,timeout=120) as f, tmp.open('wb') as out:
        shutil.copyfileobj(f,out)
    if digest(tmp)!=sha:raise ValueError('Checksum mismatch for '+filename)
    tmp.replace(dst)
    return dst
def prepare():
    for name,version,sha in [
        ('numpy','2.5.5','919eb420662b0b4ba34889df503f3d5329775b0c1d5f7e5f5af4fba8315b1e30'),
        ('mmh3','5.2.0','72d80005b7634a3a2220f81fbeb94775ebd12794623bb2e1451701ea732b4aa3')]:
        filename=f'{name}-{version}-cp312-cp312-win_amd64.whl'
        if not (folder/filename).exists() or digest(folder/filename)!=sha:
            with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json',timeout=30) as f:
                url=next(x['url'] for x in json.load(f)['urls'] if x['filename']==filename and x['digests']['sha256']==sha)
            get(filename,url,sha)
        with zipfile.ZipFile(folder/filename) as z:z.extractall(Path(sys.executable).parent)
    setup=get('studio.exe','https://github.com/DVS-code/Vice-City-Studio/releases/download/v0.5.1/Vice.City.Studio.Setup.exe',
        'e7373aa02d64f0d66c1acf01c77716e4d44c5d18b0bf076b9132a9b2d5e7e59b').read_bytes()
    # Read the vendor's embedded ZIP without running its installer.
    with zipfile.ZipFile(io.BytesIO(setup[:setup.rfind(b'PK\x05\x06')+22])) as z:
        (folder/'data').mkdir(exist_ok=True)
        (folder/'data/names.txt').write_bytes(z.read('data/names.txt'))
        os.environ['VICERPF_NAMES']=str(folder/'data/names.txt')
        for name in ('gta6ts-core.exe','vicerpf_mods.dll'):
            (tools/name).write_bytes(z.read('tools/'+name))
    for name,sha in [('VImenu.asi','9a60510b9497df1641d13a9406a2955eae954f7e517c174d55f096d6dcaf137a'),
                     ('vicerpf.exe','aeafa344145b9665879eec8e85bf56a336607cb95d8a1953a274d40cc5d3fc53')]:
        src=Path(__file__).parent/'bin'/name
        if not src.exists() or digest(src)!=sha:raise ValueError('Use the complete Fleet50 Windows release ZIP. Missing or changed '+name)
        shutil.copy2(src,tools/name)
if __name__=='__main__':prepare()
