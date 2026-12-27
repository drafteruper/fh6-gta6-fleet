"""Rebuild an existing converted fleet. Each worker has its own tunnel.WORK."""
from pathlib import Path
import json,sys,csv,contextlib
import importer
from fleet_fit import screen
from versioning import revision
from light_bundle import assemble
from concurrent.futures import ProcessPoolExecutor

def one(args):
    cfg,dest,cache=args
    importer.CACHE=None
    with (dest/(cfg['model']+'.log')).open('w') as stream,contextlib.redirect_stdout(stream):
        try:
            src,report=importer.build(cfg,dest)
            return importer.process(cfg,src,report,dest)
        except (Exception,SystemExit):
            import traceback
            traceback.print_exc(file=stream)
            return None

if __name__=='__main__':
    cache,dest=None,Path(sys.argv[1]).resolve()
    specs=list(map(screen,json.loads(Path(__file__).with_name('fleet-50.json').read_text())))
    names=[s['model'] for s in specs]
    assert len(set(names))==len(names)>0
    dest.mkdir(exist_ok=False)
    stamp=revision()
    priority=list({'eclips': 327, 'miata': 1110, 'm3_e46': 383, 'c63_amg': 2471, 'evo8_mr': 378})+['supra92','nismo','gtr97','mc12','elise','hur_evo','revuelto','r8','contgt','zr1','valk','enzo','f40','agera']
    todo=sorted(specs,key=lambda x:priority.index(x['model']) if x['model'] in priority else 99)
    if len(sys.argv)>2:
        todo=[cfg for cfg in todo if cfg['model'] in sys.argv[2:]]
        assert len(todo)==len(sys.argv)-2
    with ProcessPoolExecutor(5) as pool,(dest/'report.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['model','donor','old_wheelbase_mm','new_wheelbase_mm','scale_xyz','check','fit_warnings'])
        failed=[]
        for s,row in zip(todo,pool.map(one,[(s,dest,cache) for s in todo])):
            if not row:failed.append(s['model'])
            print(s['model'],'PASS' if row else 'FAILED',flush=True)
            writer.writerow(row or [s['model'],s['donor'],'','','','failed','see log'])
            stream.flush()
    if failed:raise SystemExit(str(failed))
    if len(todo)<len(specs):
        (dest/'partial-revision.txt').write_text(stamp)
        sys.exit()
    assemble(dest,specs,importer.tunnel.VICERPF,importer.tunnel.GAME)
    if revision()!=stamp:raise SystemExit('revision changed')
    (dest/'garage-active.txt').write_text(''.join(n+'\n' for n in names),encoding='ascii')
    (dest/'import-revision.txt').write_text(stamp)

