"""Check captured TLC logs and emit the portable evidence for the synthetic coordinator."""
import argparse
import json
from pathlib import Path
import re

from verify import CASES, HERE, JAR_SHA, config, sha

SOURCES = {
    "crates/tla-search/src/bfs.rs": "a730dd99a0b9f4decd52c846949bc1b43ab09d66f5e1bdb40e36cc22707e9259",
    "crates/tla-search/src/lib.rs": "d4597cd731640fc979af5a05fc7d5f77b8144ddf3976de3103640afde9d9a2c4",
}

def project(log):
    markers = list(re.finditer(r"^State (\d+): (.*)$", log, re.M))
    states = []
    for i, marker in enumerate(markers):
        text = log[marker.end():markers[i+1].start() if i+1<len(markers) else len(log)]
        values = lambda name: re.search(r"\b"+name+r" \|->\s*(.*)",text)[1]
        sequence = lambda name: [int(v) for v in re.findall(r"\d+",values(name))]
        events_text = re.search(r"committed \|->\s*(.*?),\s*witness \|->",text,re.S)[1]
        states.append(dict(step=int(marker[1]), transition=marker[2],
                      ready=int(values("ready").rstrip(",")), active=int(values("active").rstrip(",")),
                      windows=sequence("window"), expanded=sequence("expanded"), discovered=sequence("discovered"),
                      committed=[[int(p),int(j)] for p,j in re.findall(r"<<(\d+),\s*(\d+)>>",events_text)],
                      witness=sequence("witness"), status=re.search(r'"(\w+)"', values("status"))[1]))
    return states

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    rec_path=args.capture_dir/"receipt.json"
    raw=json.loads(rec_path.read_bytes())
    module=HERE/"SearchCoordinator.tla"
    assert sha(module)==raw["source_sha256"] and raw["jar_sha256"]==JAR_SHA
    assert len(raw["runs"])==len(CASES)
    results=[]
    for (name,w,scenario,fault,prop),run in zip(CASES,raw["runs"],strict=True):
        work=args.capture_dir/name
        assert (run["name"],run["workers"],run["scenario"],run["fault"])==(name,w,scenario,fault)
        cfg=work/"SearchCoordinator.cfg"
        assert run["cfg"]==cfg.read_text()==config(w,scenario,fault,prop)
        assert sha(cfg)==run["cfg_sha256"] and sha(work/module.name)==raw["source_sha256"]
        for stream in ("stdout","stderr"):
            assert sha(work/stream)==run[stream+"_sha256"]
        log=(work/"stdout").read_text()
        run["reported_model_depth"]=run.pop("complete_graph_depth")
        run["completed_model_graph"]=(prop is None)
        if prop:
            assert run["exit"]==12 and run["found_invariants"]==[prop]
            trace=project(log)
            assert [r["step"] for r in trace]==list(range(1,run["checker_trace_states"]+1))
            assert len(trace)==run["reported_model_depth"]
            run["shortest_mutant_trace"]=trace
        else:
            assert run["exit"]==0 and run["found_invariants"]==[]
            assert re.search(r"^Checking temporal properties for the complete state space",log,re.M)
            assert run["generated_distinct_queue"][2]==0
        results.append(run)
    mutants={r["fault"]:r["shortest_mutant_trace"][-1] for r in results if r["fault"]!="none"}
    last=mutants["out-of-order"]
    assert last["expanded"]==[0] and last["windows"]==[1,2] and last["committed"][-1]==[2,1]
    last=mutants["early"]
    assert last["status"]=="success" and last["expanded"]==[0,1] and last["windows"]==[2]
    assert mutants["lifo"]["witness"]==[0,1,3,7]
    data={**raw, "runs": results, "capture_receipt_sha256":sha(rec_path),
          "verify_script_sha256":sha(HERE/"verify.py"),
          "rust_sources":SOURCES,
          "model_source_file":module.name, "schema":"finite-search-coordinator-native-v1",
          "mutant_expected_short_witness":[0,2,6],
          "scope":"Synthetic model of candidate-stream safety coordination and weakly fair scheduler progress"}
    public=json.dumps(data,sort_keys=True,indent=2)+"\n"
    assert "/home/" not in public and "/tmp/" not in public
    args.out.write_text(public)
    print(sha(args.out))

if __name__=="__main__":
    main()
