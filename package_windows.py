"""Build the public ZIP from tracked source and two verified tool binaries only."""
import hashlib,subprocess,zipfile,sys
from pathlib import Path
root=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()
def git(*cmd):return subprocess.check_output(['git',*cmd],cwd=root)
files=git('ls-tree','-r','--name-only','HEAD').decode().splitlines()
allowed={'.gitignore','.gitattributes','LICENSE-VImenu','Install Fleet 50.cmd','native_import/requirements.txt',
         'garage-catalog.tsv','garage-drive.txt','garage-ratings.txt','garage-performance.txt',
         'native_import/drive_profiles.json','native_import/fleet-50.json','native_import/road_wheels.json'}
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    def add(name,data):
        lower=data.lower()
        for key in ('c:'+chr(92)+'users','c:/'+'users','github_'+'pat_','gh'+'p_','codex'+'-diag'):
            if key.encode() in lower or key.encode('utf-16le') in lower:raise ValueError(name)
        z.writestr('Fleet50/'+name,data)
    for f in files:
        if f not in allowed and not f.endswith(('.md','.py','.patch')):raise ValueError(f)
        b=git('show','HEAD:'+f)
        if f.endswith('.cmd'):b=b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
        if b'\0' in b:raise ValueError(f)
        add(f,b)
    for f in ('bin/VImenu.asi','bin/vicerpf.exe'):
        data=(root/f).read_bytes()
        if hashlib.sha256(data).hexdigest().encode() not in git('show','HEAD:runtime.py'):raise ValueError(f)
        add(f,data)
    for name,f in [('VImenu-notices.md','vimenu-src/THIRD_PARTY_NOTICES.md'),('VISE.txt','vimenu-src/third_party/vise/LICENSE'),
                   ('imgui.txt','vimenu-src/build/_deps/imgui-src/LICENSE.txt'),('minhook.txt','vimenu-src/build/_deps/minhook-src/LICENSE.txt'),
                   ('vicerpf.txt','vcs-src/third_party/vicerpf/LICENSE'),('vicerpf-notices.md','vcs-src/third_party/vicerpf/THIRD_PARTY_NOTICES.md')]:
        add('licenses/'+name,(root.parent/f).read_bytes())
print(hashlib.sha256(out.read_bytes()).hexdigest(),out.name)
