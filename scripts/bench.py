#!/usr/bin/env python3
"""Reproducible public TLA+ benchmark runner for diodor (exact & --fingerprint),
optional TLC v1.8.0, optional everystate, optional tla-ts, and optional sTLA+.

Runs the MIT-licensed benchmarks bundled in benchmarks/public/ and optionally the
external public benchmarks fetched by scripts/fetch-public-benchmarks.sh into
/tmp/diodor-public-benchmarks.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PUBLIC_DIR = Path("/tmp/diodor-public-benchmarks")

DISTINCT_RE = re.compile(
    r"(?:(\d[\d,]*)\s+states generated,\s+)?(\d[\d,]*)\s+distinct states(?:\s+found)?"
)
TLA_TS_DISTINCT_RE = re.compile(r"(\d[\d,]*)\s+distinct\s+states", re.IGNORECASE)


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    source: str  # "bundled" or a directory in SOURCE_DIRS
    tla_rel: str
    cfg_rel: str
    workers: int
    supports_fp: bool = True
    extra_args: tuple[str, ...] = ()
    expected_exit: tuple[int, ...] = (0,)
    notes: str = ""
    # Distinct states recorded by TLC. A different count fails the run.
    expected_distinct: int | None = None
    community_modules: bool = False


# Checkout directory of each external source below --public-dir.
SOURCE_DIRS = {
    "examples": "tlaplus-examples",
    "tidb": "tidb-tla-plus",
    "ccf": "ccf",
    "bookkeeper": "bookkeeper-tlaplus",
    "neon": "neon",
}
COMMUNITY_MODULES_DIR = "community-modules/modules"


BENCHMARKS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        name="queue",
        source="bundled",
        tla_rel="benchmarks/public/tla-ts/queue/Queue.tla",
        cfg_rel="benchmarks/public/tla-ts/queue/Queue.cfg",
        workers=1,
        expected_distinct=44_044,
    ),
    BenchmarkSpec(
        name="philosophers",
        source="bundled",
        tla_rel="benchmarks/public/tla-ts/philosophers/Philosophers.tla",
        cfg_rel="benchmarks/public/tla-ts/philosophers/Philosophers.cfg",
        workers=1,
        expected_distinct=128_889,
    ),
    BenchmarkSpec(
        name="commit",
        source="bundled",
        tla_rel="benchmarks/public/tla-ts/commit/Commit.tla",
        cfg_rel="benchmarks/public/tla-ts/commit/Commit.cfg",
        workers=1,
        expected_distinct=282_251,
    ),
    BenchmarkSpec(
        name="MCDisruptor_SPMC",
        source="examples",
        tla_rel="specifications/Disruptor/MCDisruptor_SPMC.tla",
        cfg_rel="specifications/Disruptor/MCDisruptor_SPMC.cfg",
        workers=4,
    ),
    BenchmarkSpec(
        name="MCDisruptor_MPMC",
        source="examples",
        tla_rel="specifications/Disruptor/MCDisruptor_MPMC.tla",
        cfg_rel="specifications/Disruptor/MCDisruptor_MPMC.cfg",
        workers=4,
    ),
    BenchmarkSpec(
        name="ReadersWriters",
        source="examples",
        tla_rel="specifications/ReadersWriters/MC.tla",
        cfg_rel="specifications/ReadersWriters/MC.cfg",
        workers=4,
        supports_fp=False,
        notes="temporal liveness",
    ),
    BenchmarkSpec(
        name="SlidingPuzzles",
        source="examples",
        tla_rel="specifications/SlidingPuzzles/SlidingPuzzles.tla",
        cfg_rel="specifications/SlidingPuzzles/SlidingPuzzles.cfg",
        workers=4,
        expected_exit=(12,),
        notes="goal invariant trace",
    ),
    BenchmarkSpec(
        name="FastPaxos",
        source="examples",
        tla_rel="specifications/SimplifiedFastPaxos/FastPaxos.tla",
        cfg_rel="specifications/SimplifiedFastPaxos/FastPaxos.cfg",
        workers=4,
    ),
    BenchmarkSpec(
        name="MCLamportMutex",
        source="examples",
        tla_rel="specifications/lamport_mutex/MCLamportMutex.tla",
        cfg_rel="specifications/lamport_mutex/MCLamportMutex.cfg",
        workers=4,
    ),
    BenchmarkSpec(
        name="TLCSailfish1",
        source="examples",
        tla_rel="specifications/dag-consensus/TLCSailfish1.tla",
        cfg_rel="specifications/dag-consensus/TLCSailfish1.cfg",
        workers=4,
    ),
    BenchmarkSpec(
        name="BufferedRandomAccessFile",
        source="examples",
        tla_rel="specifications/braf/BufferedRandomAccessFile.tla",
        cfg_rel="specifications/braf/BufferedRandomAccessFile.cfg",
        workers=4,
        supports_fp=False,
        notes="multi-module + action properties",
    ),
    BenchmarkSpec(
        name="PaxosCommit",
        source="examples",
        tla_rel="specifications/transaction_commit/PaxosCommit.tla",
        cfg_rel="specifications/transaction_commit/PaxosCommit.cfg",
        workers=4,
    ),
    BenchmarkSpec(
        name="QuorumVotes",
        source="bundled",
        tla_rel="benchmarks/public/synthetic/quorum-votes/QuorumVotes.tla",
        cfg_rel="benchmarks/public/synthetic/quorum-votes/QuorumVotes.cfg",
        workers=4,
        notes="vote-record sets + SYMMETRY",
        expected_distinct=829_648,
    ),
    BenchmarkSpec(
        name="AllocatorImplementation",
        source="examples",
        tla_rel="specifications/allocator/AllocatorImplementation.tla",
        cfg_rel="specifications/allocator/AllocatorImplementation.cfg",
        workers=4,
        supports_fp=False,
        notes="temporal refinement through INSTANCE",
        expected_distinct=17_701,
    ),
    BenchmarkSpec(
        name="CoffeeCan1000Beans",
        source="examples",
        tla_rel="specifications/CoffeeCan/CoffeeCan.tla",
        cfg_rel="specifications/CoffeeCan/CoffeeCan1000Beans.cfg",
        workers=4,
        supports_fp=False,
        notes="liveness over many initial states",
        expected_distinct=501_500,
    ),
    BenchmarkSpec(
        name="GameOfLife",
        source="examples",
        tla_rel="specifications/GameOfLife/GameOfLife.tla",
        cfg_rel="specifications/GameOfLife/GameOfLife.cfg",
        workers=4,
        notes="functions over tuple domains",
        expected_distinct=65_536,
    ),
    BenchmarkSpec(
        name="SlushSmall",
        source="examples",
        tla_rel="specifications/SlushProtocol/Slush.tla",
        cfg_rel="specifications/SlushProtocol/SlushSmall.cfg",
        workers=4,
        notes="PlusCal processes + message sets",
        expected_distinct=274_678,
    ),
    BenchmarkSpec(
        name="LeastCircularSubstring",
        source="examples",
        tla_rel="specifications/LeastCircularSubstring/MCLeastCircularSubstring.tla",
        cfg_rel="specifications/LeastCircularSubstring/MCLeastCircularSubstringMedium.cfg",
        workers=4,
        notes="membership in a large set of functions",
        expected_distinct=1_007_232,
    ),
    BenchmarkSpec(
        name="CheckpointCoordination",
        source="examples",
        tla_rel="specifications/CheckpointCoordination/MCCheckpointCoordination.tla",
        cfg_rel="specifications/CheckpointCoordination/MCCheckpointCoordination.cfg",
        workers=4,
        notes="nested functions + SYMMETRY",
        expected_distinct=901_692,
    ),
    BenchmarkSpec(
        name="Percolator",
        source="tidb",
        tla_rel="Percolator/Test1.tla",
        cfg_rel="Percolator/Test1.cfg",
        workers=4,
        extra_args=("-deadlock",),
        notes="nested EXCEPT + SYMMETRY",
        expected_distinct=773_718,
    ),
    BenchmarkSpec(
        name="RaftMerge",
        source="tidb",
        tla_rel="RaftMerge/RaftMerge.tla",
        cfg_rel="RaftMerge/Test1.cfg",
        workers=4,
        extra_args=("-deadlock",),
        notes="sequences, SelectSeq and LAMBDA",
        expected_distinct=908_413,
    ),
    BenchmarkSpec(
        name="CCFSingleNodeReads",
        source="ccf",
        tla_rel="tla/consistency/MCSingleNodeReads.tla",
        cfg_rel="tla/consistency/MCSingleNodeReads.cfg",
        workers=4,
        community_modules=True,
        notes="record sequences + history invariants",
        expected_distinct=210_806,
    ),
    BenchmarkSpec(
        name="LedgerChaining",
        source="bookkeeper",
        tla_rel="LedgerChaining.tla",
        cfg_rel="LedgerChaining.cfg",
        workers=4,
        community_modules=True,
        notes="sequences, CHOOSE and SUBSET",
        expected_distinct=375_963,
    ),
    BenchmarkSpec(
        name="NeonProposerAcceptor",
        source="neon",
        tla_rel="safekeeper/spec/MCProposerAcceptorStatic.tla",
        cfg_rel="safekeeper/spec/models/MCProposerAcceptorStatic_p2_a3_t2_l2.cfg",
        workers=4,
        notes="@@, CHOOSE and SUBSET",
        expected_distinct=61_403,
    ),
)


@dataclass
class RunResult:
    elapsed_s: float | None
    distinct: int | None
    exit_code: int | None
    error: str | None = None


def resolve_spec_paths(spec: BenchmarkSpec, public_dir: Path) -> tuple[Path, Path] | None:
    if spec.source == "bundled":
        base = REPO_ROOT
    else:
        base = public_dir / SOURCE_DIRS[spec.source]
        if spec.community_modules and not (public_dir / COMMUNITY_MODULES_DIR).is_dir():
            return None
    tla = base / spec.tla_rel
    cfg = base / spec.cfg_rel
    if tla.is_file() and cfg.is_file():
        return tla, cfg
    return None


def parse_distinct(output: str) -> int | None:
    matches = DISTINCT_RE.findall(output)
    if matches:
        return int(matches[-1][1].replace(",", ""))
    m = TLA_TS_DISTINCT_RE.findall(output)
    if m:
        return int(m[-1].replace(",", ""))
    return None


def diodor_version(binary: str) -> str:
    output = subprocess.run([binary, "--version"], capture_output=True, text=True, check=True).stdout
    return output.split()[-1]


def fastest(runs: list[RunResult]) -> RunResult:
    """Return the first failure, or the fastest of runs that agree on the result."""
    for run in runs:
        if run.error:
            return run
        if run.exit_code == 0 and run.distinct != runs[0].distinct:
            run.error = f"count {run.distinct}, earlier run {runs[0].distinct}"
            return run
    return min(runs, key=lambda run: run.elapsed_s or 0.0)


def check_expected(spec: BenchmarkSpec, run: RunResult) -> RunResult:
    if not run.error and spec.expected_distinct not in (None, run.distinct):
        run.error = f"count {run.distinct}, expected {spec.expected_distinct}"
    return run


def run_cmd(cmd: list[str], cwd: Path, expected_exit: tuple[int, ...], timeout_s: int) -> RunResult:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return RunResult(elapsed_s=None, distinct=None, exit_code=None, error=f"timeout>{timeout_s}s")
    elapsed = time.perf_counter() - t0
    distinct = parse_distinct(proc.stdout)
    if proc.returncode not in expected_exit:
        tail = " | ".join(line.strip() for line in proc.stdout.strip().splitlines()[-2:])
        return RunResult(
            elapsed_s=elapsed,
            distinct=distinct,
            exit_code=proc.returncode,
            error=f"exit {proc.returncode}: {tail[:80]}",
        )
    if proc.returncode == 0 and distinct is None:
        return RunResult(
            elapsed_s=elapsed,
            distinct=None,
            exit_code=proc.returncode,
            error="missing distinct-state count in output",
        )
    return RunResult(elapsed_s=elapsed, distinct=distinct, exit_code=proc.returncode)


def run_diodor(
    binary: Path,
    spec: BenchmarkSpec,
    tla: Path,
    cfg: Path,
    workers: int,
    fingerprint: bool,
    timeout_s: int,
    library: Path | None = None,
) -> RunResult:
    with tempfile.TemporaryDirectory(prefix="diodor-bench-") as tmpdir:
        cmd = [
            str(binary),
            "-workers",
            str(workers),
            "-config",
            str(cfg),
            "-metadir",
            tmpdir,
            *spec.extra_args,
        ]
        if fingerprint:
            cmd.append("--fingerprint")
        if library is not None:
            cmd.extend(["-I", str(library)])
        cmd.append(str(tla))
        return run_cmd(cmd, cwd=tla.parent, expected_exit=spec.expected_exit, timeout_s=timeout_s)


def tlc_launcher(java: str, jar: Path, library: Path | None) -> list[str]:
    return [java, "-XX:+UseParallelGC", *library_property(library), "-cp", str(jar), "tlc2.TLC"]


def stla_launcher(prefix: list[str], library: Path | None) -> list[str]:
    return [*prefix, *library_property(library), "tlc"]


def library_property(library: Path | None) -> list[str]:
    return [] if library is None else [f"-DTLA-Library={library}"]


def run_tlc(
    launcher: list[str],
    spec: BenchmarkSpec,
    tla: Path,
    cfg: Path,
    workers: int,
    timeout_s: int,
) -> RunResult:
    """Run TLC, or sTLA+, which takes TLC's options."""
    with tempfile.TemporaryDirectory(prefix="tlc-bench-") as tmpdir:
        cmd = [
            *launcher,
            "-cleanup",
            "-nowarning",
            "-workers",
            str(workers),
            "-config",
            str(cfg),
            "-metadir",
            tmpdir,
            *spec.extra_args,
            str(tla),
        ]
        return run_cmd(cmd, cwd=tla.parent, expected_exit=spec.expected_exit, timeout_s=timeout_s)


def resolve_cmd(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    parts = shlex.split(raw)
    if parts and (os.path.sep in parts[0] or (os.path.altsep and os.path.altsep in parts[0])):
        parts[0] = os.path.abspath(parts[0])
    if parts and shutil.which(parts[0]) is None:
        raise SystemExit(f"ERROR: checker not found: {parts[0]}")
    return parts


def check_parity(spec_name: str, label: str, base: RunResult, other: RunResult) -> bool:
    if base.error or other.error:
        return True
    if base.exit_code != other.exit_code:
        print(
            f"  MISMATCH on {spec_name}: diodor exit={base.exit_code} vs {label} exit={other.exit_code}",
            file=sys.stderr,
        )
        other.error = "exit code differs"
        return False
    if base.exit_code == 0:
        if base.distinct is None or other.distinct is None:
            print(
                f"  MISMATCH on {spec_name}: missing distinct-state count (diodor={base.distinct}, {label}={other.distinct})",
                file=sys.stderr,
            )
            other.error = "count differs"
            return False
        if base.distinct != other.distinct:
            print(
                f"  MISMATCH on {spec_name}: diodor={base.distinct} vs {label}={other.distinct}",
                file=sys.stderr,
            )
            other.error = "count differs"
            return False
    return True


def run_cli_checker(
    cmd_prefix: list[str],
    spec: BenchmarkSpec,
    tla: Path,
    cfg: Path,
    workers: int,
    timeout_s: int,
) -> RunResult:
    cmd = [
        *cmd_prefix,
        "-workers",
        str(workers),
        "-config",
        str(cfg),
        *spec.extra_args,
        str(tla),
    ]
    return run_cmd(cmd, cwd=tla.parent, expected_exit=spec.expected_exit, timeout_s=timeout_s)


def fmt_time(res: RunResult | None) -> str:
    if res is None:
        return "—"
    if res.error:
        return f"ERR ({res.error.split(':')[0]})"
    if res.elapsed_s is None:
        return "—"
    if res.elapsed_s < 1.0:
        return f"{res.elapsed_s:.3f}s"
    return f"{res.elapsed_s:.2f}s"


def fmt_speedup(base: RunResult | None, fast: RunResult | None) -> str:
    if (
        base is None
        or fast is None
        or base.error
        or fast.error
        or not base.elapsed_s
        or not fast.elapsed_s
    ):
        return "—"
    ratio = base.elapsed_s / fast.elapsed_s
    return f"{ratio:.1f}×" if ratio >= 1.0 else f"{ratio:.2f}×"


def find_default_diodor() -> Path:
    local = REPO_ROOT / "target" / "release" / "diodor"
    if local.is_file():
        return local
    which = shutil.which("diodor")
    if which:
        return Path(which)
    return local


def render_markdown(headers: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:" for _ in headers[1:]]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_text(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" if i == 0 else f"{{:>{w}}}" for i, w in enumerate(widths))
    lines = [fmt.format(*headers), "  ".join("-" * w for w in widths)]
    for row in rows:
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Run public TLA+ benchmarks for diodor (exact & --fingerprint), optional TLC v1.8.0, optional everystate, optional tla-ts, and optional sTLA+."
    )
    parser.add_argument(
        "--diodor",
        type=Path,
        default=find_default_diodor(),
        help="Path to diodor binary (default: target/release/diodor or PATH)",
    )
    parser.add_argument(
        "--public-dir",
        type=Path,
        default=DEFAULT_PUBLIC_DIR,
        help=f"Directory populated by scripts/fetch-public-benchmarks.sh (default: {DEFAULT_PUBLIC_DIR})",
    )
    parser.add_argument(
        "--tlc-jar",
        type=Path,
        default=None,
        help="Optional path to TLC v1.8.0 tla2tools.jar to include a TLC column",
    )
    parser.add_argument(
        "--java",
        default=os.environ.get("JAVA_BIN", "java"),
        help="Java executable to use with --tlc-jar (default: java)",
    )
    parser.add_argument(
        "--everystate",
        default=None,
        help="Optional everystate executable/command to include an everystate column",
    )
    parser.add_argument(
        "--tla-ts",
        default=None,
        help="Optional tla-ts command (e.g. 'tla-ts' or 'node /path/to/cli.js') to include a tla-ts column",
    )
    parser.add_argument(
        "--stla",
        default=None,
        help="Optional sTLA+ executable/command to include an sTLA+ column",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Run only the named benchmark(s)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only the bundled MIT-licensed benchmarks (no network fetch needed)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Override worker count for all benchmarks",
    )
    parser.add_argument(
        "--no-fp",
        action="store_true",
        help="Skip the diodor --fingerprint column",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=1,
        help="Runs per checker and benchmark; the fastest is reported (default: 1)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Per-run timeout in seconds (default: 300)",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "text"),
        default="markdown",
        help="Output table format (default: markdown)",
    )
    args = parser.parse_args(argv)
    args.diodor = args.diodor.resolve()
    args.public_dir = args.public_dir.resolve()
    if args.tlc_jar is not None:
        args.tlc_jar = args.tlc_jar.resolve()
    if os.path.sep in args.java or (os.path.altsep and os.path.altsep in args.java):
        args.java = os.path.abspath(args.java)

    if not args.diodor.is_file():
        print(
            f"ERROR: diodor binary not found at {args.diodor}. Build it with: cargo build --release --locked -p diodor",
            file=sys.stderr,
        )
        return 1

    if args.reps < 1:
        print("ERROR: --reps must be at least 1", file=sys.stderr)
        return 2

    selected = list(BENCHMARKS)
    if args.quick:
        selected = [b for b in selected if b.source == "bundled"]
    if args.only:
        wanted = {name.lower() for name in args.only}
        selected = [b for b in selected if b.name.lower() in wanted]
        if not selected:
            known = ", ".join(b.name for b in BENCHMARKS)
            print(f"ERROR: no benchmarks matched --only. Available: {known}", file=sys.stderr)
            return 2

    everystate_cmd = resolve_cmd(args.everystate)
    tla_ts_cmd = resolve_cmd(args.tla_ts)
    stla_cmd = resolve_cmd(args.stla)

    diodor = f"`diodor v{diodor_version(args.diodor)}`"
    headers = ["Benchmark", "Workers", "Distinct states", f"{diodor} (exact)"]
    if not args.no_fp:
        headers.append(f"{diodor} (`--fingerprint`)")
    if everystate_cmd:
        headers.append("everystate")
        headers.append("vs everystate")
    if args.tlc_jar:
        headers.append("TLC v1.8.0")
        headers.append("vs TLC")
    if tla_ts_cmd:
        headers.append("tla-ts")
        headers.append("vs tla-ts")
    if stla_cmd:
        headers.append("sTLA+")
        headers.append("vs sTLA+")

    rows: list[list[str]] = []
    missing_external: list[str] = []
    parity_failures = 0
    run_failures = 0

    for spec in selected:
        resolved = resolve_spec_paths(spec, args.public_dir)
        if resolved is None:
            if spec.source == "bundled":
                print(f"ERROR: {spec.name}: bundled files are missing", file=sys.stderr)
                run_failures += 1
            else:
                missing_external.append(spec.name)
            continue
        tla, cfg = resolved
        workers = args.workers if args.workers is not None else spec.workers

        print(f"Running {spec.name} ({workers}w)...", file=sys.stderr, flush=True)
        library = args.public_dir / COMMUNITY_MODULES_DIR if spec.community_modules else None

        def diodor_run(fingerprint: bool) -> RunResult:
            runs = [
                run_diodor(
                    args.diodor, spec, tla, cfg, workers, fingerprint, args.timeout, library
                )
                for _ in range(args.reps)
            ]
            return fastest([check_expected(spec, run) for run in runs])

        exact_res = diodor_run(fingerprint=False)
        if exact_res.error:
            run_failures += 1

        fp_res: RunResult | None = None
        if not args.no_fp and spec.supports_fp:
            fp_res = diodor_run(fingerprint=True)
            if fp_res.error:
                run_failures += 1
            if not check_parity(spec.name, "--fingerprint", exact_res, fp_res):
                parity_failures += 1

        ev_res: RunResult | None = None
        if everystate_cmd:
            ev_res = fastest(
                [
                    run_cli_checker(everystate_cmd, spec, tla, cfg, workers, args.timeout)
                    for _ in range(args.reps)
                ]
            )
            if ev_res.error:
                run_failures += 1
            if not check_parity(spec.name, "everystate", exact_res, ev_res):
                parity_failures += 1

        tlc_res: RunResult | None = None
        if args.tlc_jar:
            launcher = tlc_launcher(args.java, args.tlc_jar, library)
            tlc_res = fastest(
                [
                    run_tlc(launcher, spec, tla, cfg, workers, args.timeout)
                    for _ in range(args.reps)
                ]
            )
            if tlc_res.error:
                run_failures += 1
            if not check_parity(spec.name, "TLC", exact_res, tlc_res):
                parity_failures += 1

        ts_res: RunResult | None = None
        if tla_ts_cmd:
            ts_res = fastest(
                [
                    run_cli_checker(tla_ts_cmd, spec, tla, cfg, workers, args.timeout)
                    for _ in range(args.reps)
                ]
            )
            if ts_res.error:
                run_failures += 1
            if not check_parity(spec.name, "tla-ts", exact_res, ts_res):
                parity_failures += 1

        stla_res: RunResult | None = None
        if stla_cmd:
            launcher = stla_launcher(stla_cmd, library)
            stla_res = fastest(
                [
                    run_tlc(launcher, spec, tla, cfg, workers, args.timeout)
                    for _ in range(args.reps)
                ]
            )
            if stla_res.error:
                run_failures += 1
            if not check_parity(spec.name, "sTLA+", exact_res, stla_res):
                parity_failures += 1

        # Without a good exact run nothing has checked the other results, so show no speed-up.
        best_rs = exact_res
        if (
            not exact_res.error
            and fp_res
            and not fp_res.error
            and (fp_res.elapsed_s or 0.0) < (exact_res.elapsed_s or 0.0)
        ):
            best_rs = fp_res
        distinct_str = f"{exact_res.distinct:,}" if exact_res.distinct is not None else "—"

        row = [f"`{spec.name}`" if args.format == "markdown" else spec.name, f"{workers}w", distinct_str, fmt_time(exact_res)]
        if not args.no_fp:
            row.append(fmt_time(fp_res))
        if everystate_cmd:
            row.append(fmt_time(ev_res))
            row.append(fmt_speedup(ev_res, best_rs))
        if args.tlc_jar:
            row.append(fmt_time(tlc_res))
            row.append(fmt_speedup(tlc_res, best_rs))
        if tla_ts_cmd:
            row.append(fmt_time(ts_res))
            row.append(fmt_speedup(ts_res, best_rs))
        if stla_cmd:
            row.append(fmt_time(stla_res))
            row.append(fmt_speedup(stla_res, best_rs))
        rows.append(row)

    if missing_external:
        print(
            f"Note: skipped {len(missing_external)} external spec(s) not found in {args.public_dir} "
            f"({', '.join(missing_external)}). Fetch them with: bash scripts/fetch-public-benchmarks.sh",
            file=sys.stderr,
        )

    if not rows:
        print("No benchmarks were executed.", file=sys.stderr)
        return 1

    if args.format == "markdown":
        print(render_markdown(headers, rows))
    else:
        print(render_text(headers, rows))

    return 1 if (parity_failures or run_failures) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
