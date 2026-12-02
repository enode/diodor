#!/usr/bin/env python3
"""Verify bounded search-coordinator controls using pinned native TLC."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic
import tempfile

HERE = Path(__file__).resolve().parent
JAR_SHA = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
SEED = "29437611"
FP = "17"
NORMAL = ["RefClosed", "ExactCommittedPrefix", "NoEarlySuccess", "MinimalWitness",
          "StopAtFirstBad", "ReadyAndDepth", "RawPrefixContainsAllKinds"]
CASES = [
    *( (f"{scenario}-{workers}", workers, scenario, "none", None)
       for workers in (1,8) for scenario in ("clean", "ties", "short", "rejected", "duplicate") ),
    ("mutant-out-of-order",8,"ties","out-of-order","ExactCommittedPrefix"),
    ("mutant-early-finish",8,"clean","early","NoEarlySuccess"),
    ("mutant-cross-layer",8,"short","lifo","MinimalWitness"),
]

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def config(workers, scenario, fault, violation):
    properties = NORMAL if violation is None else ["RefClosed", violation]
    return (f'CONSTANTS Workers = {workers}\n    Scenario = "{scenario}"\n    Fault = "{fault}"\n'
            'SPECIFICATION Spec\n' + ''.join(f'INVARIANT {inv}\n' for inv in properties)
            + ('PROPERTY EventuallySettles\n' if violation is None else ''))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--java", required=True, type=Path)
    parser.add_argument("--jar", required=True, type=Path)
    parser.add_argument("--cpu", help="optional Linux CPU affinity list for reproducing timings")
    parser.add_argument("--timeout", type=int, default=90, help="wall seconds per configuration")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--case", choices=[row[0] for row in CASES])
    args = parser.parse_args()
    args.jar = args.jar.resolve(strict=True)
    args.java = args.java.resolve(strict=True)
    if not __debug__:
        sys.exit("Verification requires Python assertions to be enabled.")
    if sha(args.jar) != JAR_SHA:
        sys.exit("The jar does not match the TLC 1.7.4 release checksum.")
    out = args.out or Path(tempfile.mkdtemp(prefix="search-coordinator-"))
    if args.out:
        out.mkdir(mode=0o700)
    env = dict(PATH="/usr/bin:/bin", LC_ALL="C.UTF-8", TZ="UTC")
    source = HERE/"SearchCoordinator.tla"
    version = subprocess.run([args.java, "-version"], env=env, capture_output=True, text=True, check=True)
    receipt = dict(jar_sha256=JAR_SHA, java_sha256=sha(args.java), jdk=version.stderr.strip(),
                   captured_utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha(source),
                   cpu=args.cpu, timeout_s=args.timeout, jvm_args=["-Xmx192m"], tlc_workers=1, runs=[])
    for name, workers, scenario, fault, violation in CASES:
        if args.case and args.case != name:
            continue
        work = out/name
        work.mkdir()
        (work/source.name).write_bytes(source.read_bytes())
        cfg = work/"SearchCoordinator.cfg"
        cfg.write_text(config(workers,scenario,fault,violation))
        suffix = ["-workers","1","-seed", SEED, "-fp",FP,"-metadir","states",
                  "-config",cfg.name,source.name]
        argv = [str(args.java),"-Xmx192m","-cp",str(args.jar),"tlc2.TLC",*suffix]
        prefix = ["taskset", "-c", args.cpu, "nice", "-n", "19"] if args.cpu else []
        begin = monotonic()
        with (work/"stdout").open("wb") as stdout, (work/"stderr").open("wb") as stderr:
            proc = subprocess.run(prefix + argv, cwd=work,
                                  env=env, stdout=stdout,stderr=stderr,timeout=args.timeout)
        wall = monotonic()-begin
        log = (work/"stdout").read_text()
        counters = re.search(r"([\d,]+) states generated, ([\d,]+) distinct states found, ([\d,]+) states left",log)
        depth = re.search(r"depth of the complete state graph search is ([\d,]+)",log)
        found = re.findall(r"^Error: Invariant (\w+) is violated\.$", log, re.M)
        witnesses = re.findall(r"^State (\d+):", log, re.M)
        item=dict(name=name, workers=workers, scenario=scenario, fault=fault, expected_invariant=violation,
                  exit=proc.returncode, found_invariants=found, cfg=cfg.read_text(), cfg_sha256=sha(cfg),
                  stdout_sha256=sha(work/"stdout"), stderr_sha256=sha(work/"stderr"),
                  wall_s=round(wall,6), argv=suffix, complete_graph_depth=int(depth[1]) if depth else None,
                  generated_distinct_queue=[int(g.replace(",","")) for g in counters.groups()] if counters else None,
                  checker_trace_states=len(witnesses))
        receipt["runs"].append(item)
        (out/"receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
        print(name,proc.returncode,item["generated_distinct_queue"],found,len(witnesses),flush=True)
        if violation:
            assert proc.returncode==12 and found==[violation] and witnesses
        else:
            assert proc.returncode == 0 and "No error has been found" in log and not found
            assert "Checking temporal properties for the complete state space" in log
            assert counters and int(counters[3].replace(",", "")) == 0
        assert counters and "Finished in" in log
    print(out/"receipt.json")

if __name__=="__main__":
    main()
