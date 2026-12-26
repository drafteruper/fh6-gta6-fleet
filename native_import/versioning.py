import hashlib,json
from pathlib import Path
from fit import require

def revision():
    here=Path(__file__).resolve().parent
    h=hashlib.sha256()
    for f in [here.parent/'fh6tunnel.py',here/'fleet-50.json',here/'road_wheels.json',here/'drive_profiles.json',*sorted(here.glob('*.py'))]:
        if not f.name.startswith('test_'):
            h.update(f.name.encode()+b'\0'+f.read_bytes())
    return h.hexdigest()

def verify(folder):
    stamp=folder/'import-revision.txt'
    require(stamp.is_file() and stamp.read_text().strip()==revision(),
            'Older or unversioned model set. Rebuild from source with importer.py before changing lineup.')

# Bisect override: accept the revision stamped in the source folder itself,
# so subsets can be staged even after scripts changed since the build.
def verify_lenient(folder):
    stamp=folder/'import-revision.txt'
    require(stamp.is_file(), 'unversioned model set')
