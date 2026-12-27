"""Release launcher. No administrator rights or persistent environment changes."""
import os, re, json, sys, winreg, ctypes, shutil, subprocess, tempfile
from pathlib import Path
import runtime

root=Path(__file__).resolve().parent
def choose(label,paths,valid):
    found=list(dict.fromkeys(p.resolve() for p in paths if valid(p)))
    if len(found)==1:return found[0]
    print('Choose',label,flush=True)
    script="""Add-Type -AssemblyName System.Windows.Forms
$d=New-Object System.Windows.Forms.FolderBrowserDialog
$d.Description=$env:FLEET_LABEL
$d.ShowNewFolderButton=$false
if($d.ShowDialog() -eq 'OK'){[Console]::OutputEncoding=[Text.Encoding]::UTF8;Write-Output $d.SelectedPath}"""
    s=subprocess.check_output(['powershell.exe','-NoProfile','-STA','-Command',script],
        env=dict(os.environ,FLEET_LABEL=label)).decode('utf-8-sig').strip()
    if not s or not valid(Path(s)):sys.exit('Missing or invalid '+label)
    return Path(s).resolve()

def detect():
    drives=[Path(c+':/') for c in 'CDEFGHIJKLMNOPQRSTUVWXYZAB' if ctypes.windll.kernel32.GetDriveTypeW(c+':\\')==3]
    homes=[Path.home()/'Desktop',Path.home()/'Downloads',Path.home()/'Documents',*drives,*(d/'Games' for d in drives)]
    larp=choose('configured LarpCity folder containing bin and game-dir.txt',
        [h/name for h in homes for name in ['Larp','LarpCity']],
        lambda p:(p/'bin/larp.exe').is_file() and (p/'game-dir.txt').is_file())
    game=Path((larp/'game-dir.txt').read_text(encoding='utf-8-sig').strip().strip('"'))
    if not all((game/f).is_file() for f in ('data.rpf','levels.rpf','packs.rpf')):
        sys.exit('Configure LarpCity to use your installed GTA6 game folder first.')
    steam=[d/'SteamLibrary' for d in drives]+[Path(os.environ['ProgramFiles(x86)'])/'Steam']
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,r'Software\Valve\Steam') as k:
            steam.append(Path(winreg.QueryValueEx(k,'SteamPath')[0]))
    except OSError:pass
    for base in steam.copy():
        f=base/'steamapps/libraryfolders.vdf'
        if f.is_file():
            steam.extend(Path(x.replace('\\\\','\\')) for x in re.findall(r'"path"\s*"([^"]+)"',f.read_text(encoding='utf8',errors='replace')))
    cars=choose('FH6 media/Cars folder containing car ZIPs',
        [s/'steamapps/common'/n/'media/Cars' for s in steam for n in ['ForzaHorizon6','Forza Horizon 6']],
        lambda p:p.is_dir() and any(p.glob('*.zip')))
    return larp,game,cars

def main():
    os.chdir(root)
    larp,game,cars=detect()
    print('LarpCity:',larp,'\nGTA6:',game,'\nFH6:',cars,flush=True)
    if '--report' in sys.argv:
        from report import report
        logs=larp/'data/7952987A'
        if not (logs/'crashes.log').exists():sys.exit('No local crash log found.')
        out=runtime.folder/'crash-summary.json'
        out.write_text(json.dumps(list(report(logs))[-10:],indent=2))
        print('Review the local summary before sharing:',out)
        return
    if '--detect' in sys.argv:return
    if 'larp.exe' in subprocess.check_output(['tasklist','/fo','csv'],text=True,errors='replace').lower():
        sys.exit('Exit the game before setup.')
    mods=larp/'mods'
    if not mods.is_dir():sys.exit('Start LarpCity and configure its mod loader first.')
    cache=runtime.folder
    checkonly='--check' in sys.argv
    if not checkonly:
        reserve=10*1024**3+sum((game/f).stat().st_size for f in ['levels.rpf','packs.rpf','data.rpf'])
        local=20*1024**3
        if shutil.disk_usage(cache).free<local or shutil.disk_usage(larp).free<reserve+(local if cache.drive==larp.drive else 0):
            sys.exit(f'Allow 20 GiB for building and approximately {reserve/1024**3:.1f} GiB for the mod archives.')
        message=(f'Build 55 cars locally and install to {mods}?\n\nThis downloads tools, rebuilds mod archives and replaces VImenu and garage data. '
                 'Back up mods, saves and UI first. Experimental offline build. Driving crashes are under investigation.')
        if ctypes.windll.user32.MessageBoxW(None,message,'Fleet 50',0x134)!=6:sys.exit('Cancelled.')
    runtime.prepare()
    work=Path(tempfile.mkdtemp(dir=cache,prefix='build-'))
    print('Build folder:',work,flush=True)
    for action in (['check'] if checkonly else ['check','build','install']):
        subprocess.run([sys.executable,'-B','-u',root/'fleet.py',action,'--cars',cars,'--game',game,
                        '--larp',larp,'--work',work],check=True)
    if not checkonly:print('Start LarpCity in offline single-player and press backslash in free roam.')
if __name__=='__main__':main()
