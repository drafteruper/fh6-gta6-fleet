"""Summarize local LarpCity failures without exporting traces, paths or identifiers."""
import json, re, sys
from pathlib import Path
from datetime import datetime
def report(folder):
    folder=Path(folder)
    traces=(folder/'crashes.log').read_text(errors='replace')
    sessions={}
    for block in re.split(r'(?m)^unix time ',traces)[1:]:
        header=block.splitlines()[0]
        m=re.search(r'(\d{10}).*?process\s*(?:, process\s*)?(\d+)',header)
        if not m:continue
        stamp,pid=m.groups()
        if 'unix time' in header and pid[:len(pid)//2]==pid[len(pid)//2:]:pid=pid[:len(pid)//2]
        for fault in block.split('larp: unhandled exception ')[1:]:
            exc=re.match(r'(0x[\da-f]+) at larp-image-([\da-f]+)\.dll\+(0x[\da-f]+)',fault,re.I)
            if not exc:continue
            frames=re.findall(r'(?m)^\s*#\d+\s+larp-image-[\da-f]+\.dll\+(0x[\da-f]+)',fault,re.I)
            sessions.setdefault(pid,[]).append((int(stamp),exc.groups(),frames))
    for path in sorted((folder/'temp').glob('*.crash.log')):
        m=re.search(r'-(\d{8}-\d{6})-(\d+)\.crash.log$',path.name)
        if not m:continue
        dt=datetime.strptime(m[1],'%Y%m%d-%H%M%S')
        rows=[r for r in sessions.get(m[2],[]) if abs(r[0]-dt.timestamp())<10]
        if not rows:continue
        raw=path.read_text(errors='replace')
        def field(pattern):
            match=re.search(pattern,raw,re.M)
            return match[1] if match else None
        stamp,(code,image,offset),frames=rows[-1]
        yield dict(date=dt.isoformat(),code=code,image=image,offset=offset,stack=frames[:12],
                   runtime=field(r'^Game Running Time: ([0-9hms:]+)'),vehicles=field(r'^Cars: (\d+/\d+)'),
                   requests=field(r'^Streaming Requests: (\d+)'),pool=field(r'^Pool: (\d+/\d+)'),
                   tileMB=field(r'^TileHeap: used \((\d+)Mb'),donor=field(r"^Current Vehicle: ([\w '.-]{1,48}) \[T:"))
if __name__=='__main__':
    print(json.dumps(list(report(Path(sys.argv[1])/'data/7952987A'))[-10:],indent=2))
