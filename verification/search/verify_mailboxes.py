"""Independent small normal controls for full-mailbox progress."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic
import argparse, json, re, subprocess, sys

from verify import JAR_SHA

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

p=argparse.ArgumentParser()
p.add_argument('--java',type=Path,required=True)
p.add_argument('--jar',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--cpu', help='optional Linux CPU affinity list')
args=p.parse_args()
java,jar=map(Path.resolve,(args.java,args.jar))
if not __debug__ or sha(jar) != JAR_SHA:
    sys.exit('The mailbox check requires TLC 1.7.4 and Python assertions.')
prefix = ['taskset', '-c', args.cpu, 'nice', '-n', '10'] if args.cpu else []
args.out.mkdir(mode=0o700)
module=Path(__file__).with_name('Mailboxes.tla')
env=dict(PATH='/usr/bin:/bin', LC_ALL='C.UTF-8', TZ='UTC')
runs=[]
for capacity in (1,2):
    for fail in (False,True):
        k=f'capacity-{capacity}-{"fail" if fail else "pass"}'
        work=args.out/k
        work.mkdir()
        (work/module.name).write_bytes(module.read_bytes())
        cfg=work/'Mailboxes.cfg'
        cfg.write_text(f'CONSTANTS Capacity = {capacity}\nFailFirst = {str(fail).upper()}\n'
                       'SPECIFICATION Spec\nINVARIANT CapacityRespected\nINVARIANT Prefix\n'
                       'INVARIANT Terminal\nPROPERTY EventuallySettles\n')
        argv=['-workers','1','-seed','29437611','-fp','17','-metadir','states','-config',cfg.name,module.name]
        begin=monotonic()
        with (work/'stdout').open('wb') as stdout, (work/'stderr').open('wb') as stderr:
            proc=subprocess.run(prefix + [str(java),'-Xmx128m',
                                 '-cp',str(jar),'tlc2.TLC',*argv],
                                cwd=work,env=env,stdout=stdout,stderr=stderr,timeout=90)
        wall=monotonic()-begin
        log=(work/'stdout').read_text()
        stats=re.search(r'(\d+) states generated, (\d+) distinct states found, (\d+) states left',log)
        depth=re.search(r'depth of the complete state graph search is (\d+)',log)
        assert proc.returncode==0 and stats and depth and 'No error has been found' in log
        assert 'Checking temporal properties for the complete state space' in log and stats[3]=='0'
        runs.append(dict(name=k, capacity=capacity, fail_first=fail, source_sha256=sha(module),
                         config=cfg.read_text(), config_sha256=sha(cfg), argv=argv, exit=proc.returncode,
                         counters=list(map(int,stats.groups())), depth=int(depth[1]), wall_s=wall,
                         stdout_sha256=sha(work/'stdout'), stderr_sha256=sha(work/'stderr')))
        print(k,runs[-1]['counters'],runs[-1]['depth'],flush=True)
version=subprocess.run([java,'-version'],env=env,capture_output=True,text=True,check=True)
results=dict(schema='mailbox-positive-controls-v1',captured_utc=datetime.now(timezone.utc).isoformat(),
             jar_sha256=JAR_SHA,java_sha256=sha(java),jdk=version.stderr,cpu=args.cpu,jvm_args=['-Xmx128m'],
             runs=runs,weak_fairness='WF_s(Next)')
(args.out/'receipt.json').write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
