#!/usr/bin/env python3
"""Reproducible public TLA+ benchmark runner for diodor (exact & --fingerprint),
optional TLC v1.8.0, optional everystate, and optional tla-ts.

Runs the 3 MIT-licensed benchmarks bundled in benchmarks/public/tla-ts/ and
optionally the 10 external public benchmarks fetched by
scripts/fetch-public-benchmarks.sh into /tmp/diodor-public-benchmarks.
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
    source: str  # "bundled" | "examples" | "raft"
    tla_rel: str
    cfg_rel: str
    workers: int
    supports_fp: bool = True
    extra_args: tuple[str, ...] = ()
    expected_exit: tuple[int, ...] = (0,)
    notes: str = ""


BENCHMARKS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        name="queue",
        source="bundled",
        tla_rel="benchmarks/public/tla-ts/queue/Queue.tla",
        cfg_rel="benchmarks/public/tla-ts/queue/Queue.cfg",
        workers=1,
    ),
    BenchmarkSpec(
        name="philosophers",
        source="bundled",
        tla_rel="benchmarks/public/tla-ts/philosophers/Philosophers.tla",
        cfg_rel="benchmarks/public/tla-ts/philosophers/Philosophers.cfg",
        workers=1,
    ),
    BenchmarkSpec(
        name="commit",
        source="bundled",
        tla_rel="benchmarks/public/tla-ts/commit/Commit.tla",
        cfg_rel="benchmarks/public/tla-ts/commit/Commit.cfg",
        workers=1,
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
        name="RaftWithReconfigSingleServer",
        source="raft",
        tla_rel="RaftWithReconfigSingleServer.tla",
        cfg_rel="RaftWithReconfigSingleServer.cfg",
        workers=4,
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
        tla = REPO_ROOT / spec.tla_rel
        cfg = REPO_ROOT / spec.cfg_rel
    elif spec.source == "examples":
        tla = public_dir / "tlaplus-examples" / spec.tla_rel
        cfg = public_dir / "tlaplus-examples" / spec.cfg_rel
    elif spec.source == "raft":
        tla = public_dir / "raft" / spec.tla_rel
        cfg = public_dir / "raft" / spec.cfg_rel
    else:
        return None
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
        cmd.append(str(tla))
        return run_cmd(cmd, cwd=tla.parent, expected_exit=spec.expected_exit, timeout_s=timeout_s)


def run_tlc(
    java: str,
    jar: Path,
    spec: BenchmarkSpec,
    tla: Path,
    cfg: Path,
    workers: int,
    timeout_s: int,
) -> RunResult:
    with tempfile.TemporaryDirectory(prefix="tlc-bench-") as tmpdir:
        cmd = [
            java,
            "-XX:+UseParallelGC",
            "-cp",
            str(jar),
            "tlc2.TLC",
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
    return parts


def check_parity(spec_name: str, label: str, base: RunResult, other: RunResult) -> bool:
    if base.error or other.error:
        return True
    if base.exit_code != other.exit_code:
        print(
            f"  MISMATCH on {spec_name}: diodor exit={base.exit_code} vs {label} exit={other.exit_code}",
            file=sys.stderr,
        )
        return False
    if base.exit_code == 0:
        if base.distinct is None or other.distinct is None:
            print(
                f"  MISMATCH on {spec_name}: missing distinct-state count (diodor={base.distinct}, {label}={other.distinct})",
                file=sys.stderr,
            )
            return False
        if base.distinct != other.distinct:
            print(
                f"  MISMATCH on {spec_name}: diodor={base.distinct} vs {label}={other.distinct}",
                file=sys.stderr,
            )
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
    return f"{base.elapsed_s / fast.elapsed_s:.1f}×"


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
        description="Run public TLA+ benchmarks for diodor (exact & --fingerprint), optional TLC v1.8.0, optional everystate, and optional tla-ts."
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
        "--only",
        nargs="+",
        default=None,
        help="Run only the named benchmark(s)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only the 3 bundled MIT-licensed tla-ts benchmarks (no network fetch needed)",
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

    headers = ["Benchmark", "Workers", "Distinct states", "diodor (exact)"]
    if not args.no_fp:
        headers.append("diodor (`--fingerprint`)")
    if everystate_cmd:
        headers.append("everystate")
        headers.append("vs everystate")
    if args.tlc_jar:
        headers.append("TLC v1.8.0")
        headers.append("vs TLC")
    if tla_ts_cmd:
        headers.append("tla-ts")
        headers.append("vs tla-ts")

    rows: list[list[str]] = []
    missing_external: list[str] = []
    parity_failures = 0
    run_failures = 0

    for spec in selected:
        resolved = resolve_spec_paths(spec, args.public_dir)
        if resolved is None:
            missing_external.append(spec.name)
            continue
        tla, cfg = resolved
        workers = args.workers if args.workers is not None else spec.workers

        print(f"Running {spec.name} ({workers}w)...", file=sys.stderr, flush=True)
        exact_res = run_diodor(
            args.diodor, spec, tla, cfg, workers, fingerprint=False, timeout_s=args.timeout
        )
        if exact_res.error:
            run_failures += 1

        fp_res: RunResult | None = None
        if not args.no_fp and spec.supports_fp:
            fp_res = run_diodor(
                args.diodor, spec, tla, cfg, workers, fingerprint=True, timeout_s=args.timeout
            )
            if fp_res.error:
                run_failures += 1
            if not check_parity(spec.name, "--fingerprint", exact_res, fp_res):
                parity_failures += 1

        ev_res: RunResult | None = None
        if everystate_cmd:
            ev_res = run_cli_checker(everystate_cmd, spec, tla, cfg, workers, timeout_s=args.timeout)
            if ev_res.error:
                run_failures += 1
            if not check_parity(spec.name, "everystate", exact_res, ev_res):
                parity_failures += 1

        tlc_res: RunResult | None = None
        if args.tlc_jar:
            tlc_res = run_tlc(
                args.java, args.tlc_jar, spec, tla, cfg, workers, timeout_s=args.timeout
            )
            if tlc_res.error:
                run_failures += 1
            if not check_parity(spec.name, "TLC", exact_res, tlc_res):
                parity_failures += 1

        ts_res: RunResult | None = None
        if tla_ts_cmd:
            ts_res = run_cli_checker(tla_ts_cmd, spec, tla, cfg, workers, timeout_s=args.timeout)
            if ts_res.error:
                run_failures += 1
            if not check_parity(spec.name, "tla-ts", exact_res, ts_res):
                parity_failures += 1

        best_rs = fp_res if (fp_res and not fp_res.error and fp_res.elapsed_s and exact_res.elapsed_s and fp_res.elapsed_s < exact_res.elapsed_s) else exact_res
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
