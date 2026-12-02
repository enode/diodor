"""Derive an independent small oracle from the exact measured fixture bytes."""
from hashlib import sha256
from pathlib import Path
import json
import re

root=Path(__file__).resolve().parent
source=(root/'SearchCoordinator.tla').read_bytes()
native=json.loads((root/'search-coordinator.json').read_text())
assert sha256(source).hexdigest()==native['source_sha256']
text=source.decode()
raw=re.search(r'Streams == <<(.*?)>>\s*Raw\(p\)',text,re.S)[1]
streams=[[int(v) for v in re.findall(r'\d+', m)] for m in re.findall(r'<<(.*?)>>',raw,re.S)]
assert len(streams)==9 and 'Admit(t) == t # 8' in text
expected={
    'ties': ('t', {5,6,7}),
    'short': ('t', {6,7}),
    'rejected': ('t', {8}),
    'duplicate': ('edge', {(2,1)}),
    'clean': ('t',set()),
}
assert all(s in text for s in (
    'Scenario = "ties" -> t \\in {5, 6, 7}', 'Scenario = "short" -> t \\in {6, 7}',
    'Scenario = "rejected" -> t = 8', 'Scenario = "duplicate" -> p = 2 /\\ t = 1'))
# Enumerate admitted simple paths. Each key uses depth and the ordered callback sequence.
def traverse(states, actions):
    yield states,actions
    for number, target in enumerate(streams[states[-1]],1):
        if target!=8 and target not in states:
            yield from traverse((*states,target),(*actions,number))
paths=sorted(traverse((0,),()),key=lambda p:(len(p[1]),p[1]))
first={}
for states,actions in paths:
    first.setdefault(states[-1],(states,actions))

def outcome(scenario):
    assert all(x['exit']==0 for x in native['runs'] if x['scenario']==scenario and x['fault']=='none')
    kind,bad=expected[scenario]
    events=[]
    edges=[]
    observations=[["init",0],["invariant",0]]
    discovered={0:[0,1,None]}
    dequeued=0
    ready=1
    witness=None
    verdict='success'
    def body():
        nonlocal ready,dequeued,witness,verdict
        for p,(states,actions) in first.items():
            dequeued+=1
            p_id=discovered[p][0]
            for i,t in enumerate(streams[p],1):
                events.append([p_id,p,i,t])
                observations.extend([["produced",p,i,t],["raw",p_id,p,i,t]])
                fresh=t!=8 and t not in discovered
                if fresh or t==8:
                    observations.append(["invariant",t])
                inv_bad=kind=='t' and t in bad and (fresh or t==8)
                if not inv_bad:
                    observations.append(["action",p,i,t])
                action_bad=kind=='edge' and (p,t) in bad
                if fresh:
                    discovered[t]=[len(discovered),len(states)+1,[p_id,p,i,t]]
                if t!=8:
                    edges.append([p_id,discovered[t][0],p,i,t])
                if inv_bad or action_bad:
                    verdict='invariant' if inv_bad else 'action'
                    trace=[]
                    for parent,index,child in zip(states,actions,states[1:]):
                        trace.append([parent,index,child,discovered[child][0]])
                    trace.append([p,i,t,discovered[t][0] if t in discovered else None])
                    witness=[0,trace]
                    return
                ready+=fresh
    body()
    return dict(outcome=verdict, exit={'success':0,'invariant':12,'action':13}[verdict],
                counters=[1+len(events),len(discovered),ready-dequeued],
                depth=list(discovered.values())[-1][1],steps=witness,
                states=[[p,depth,pred] for p,(_,depth,pred) in discovered.items()],
                raw=events, edges=edges, observations=observations)

data=dict(tla_sha256=native['source_sha256'],
          streams=streams, cases={s:outcome(s) for s in expected})
(Path(__file__).resolve().parent/'golden.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
