#!/usr/bin/env python3
"""Curated public tlaplus/Examples differential check against TLC v1.8.0.

Runs a curated set of high-signal real-world TLA+ specifications from a pinned
tlaplus/Examples checkout through TLC v1.8.0 and diodor (-workers 1 and
-workers 4), asserting identical exit codes and distinct state counts.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

EXAMPLES_COMMIT = "b4f5c74b7cdd9cc7735ed9451858901d330b7815"

# Curated high-signal specs covering liveness, constraints, symmetry,
# distributed protocols, puzzles, and lazy symbolic unions.
CURATED_SPECS: tuple[tuple[str, str], ...] = (
    ("Disruptor/MCDisruptor_SPMC.tla", "Disruptor/MCDisruptor_SPMC.cfg"),
    ("Disruptor/MCDisruptor_MPMC.tla", "Disruptor/MCDisruptor_MPMC.cfg"),
    ("allocator/SimpleAllocator.tla", "allocator/SimpleAllocator.cfg"),
    ("allocator/SchedulingAllocator.tla", "allocator/SchedulingAllocator.cfg"),
    ("ReadersWriters/MC.tla", "ReadersWriters/MC.cfg"),
    ("chang_roberts/MCChangRoberts.tla", "chang_roberts/MCChangRoberts.cfg"),
    ("DieHard/DieHard.tla", "DieHard/DieHard.cfg"),
    (
        "DiningPhilosophers/DiningPhilosophers.tla",
        "DiningPhilosophers/DiningPhilosophers.cfg",
    ),
    ("echo/MCEcho.tla", "echo/MCEcho.cfg"),
    ("SimplifiedFastPaxos/FastPaxos.tla", "SimplifiedFastPaxos/FastPaxos.cfg"),
    ("lamport_mutex/MCLamportMutex.tla", "lamport_mutex/MCLamportMutex.cfg"),
    (
        "MissionariesAndCannibals/MissionariesAndCannibals.tla",
        "MissionariesAndCannibals/MissionariesAndCannibals.cfg",
    ),
    ("transaction_commit/TCommit.tla", "transaction_commit/TCommit.cfg"),
    ("transaction_commit/TwoPhase.tla", "transaction_commit/TwoPhase.cfg"),
    ("transaction_commit/PaxosCommit.tla", "transaction_commit/PaxosCommit.cfg"),
)

DISTINCT_RE = re.compile(r"(\d[\d,]*)\s+distinct states found")


def parse_distinct(output: str) -> int | None:
    matches = DISTINCT_RE.findall(output)
    if not matches:
        return None
    return int(matches[-1].replace(",", ""))


def sha256_arg(value: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise argparse.ArgumentTypeError("expected a 64-character hex SHA-256 digest")
    return value.lower()


def verify_sha256(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise SystemExit(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )


def run_cmd(cmd: list[str], cwd: Path, timeout: int) -> tuple[int | None, str, float]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return None, out, time.monotonic() - t0


def check_spec(
    spec_root: Path,
    tla_rel: str,
    cfg_rel: str,
    java: str,
    jar: Path,
    diodor: Path,
    timeout: int,
) -> tuple[bool, str]:
    tla_path = spec_root / tla_rel
    cfg_path = spec_root / cfg_rel
    if not tla_path.is_file() or not cfg_path.is_file():
        return False, f"MISSING {tla_rel} / {cfg_rel}"

    with tempfile.TemporaryDirectory() as metadir:
        tlc_cmd = [
            java,
            "-XX:+UseParallelGC",
            "-cp",
            str(jar),
            "tlc2.TLC",
            "-workers",
            "auto",
            "-nowarning",
            "-cleanup",
            "-metadir",
            metadir,
            "-config",
            cfg_path.name,
            tla_path.name,
        ]
        tlc_rc, tlc_out, tlc_dt = run_cmd(tlc_cmd, tla_path.parent, timeout)
    if tlc_rc is None:
        return False, f"TIMEOUT {tla_rel} (tlc >{timeout}s)"
    tlc_dist = parse_distinct(tlc_out)
    if tlc_rc == 0 and tlc_dist is None:
        return False, f"MISSING TLC DISTINCT COUNT {tla_rel}:\n{tlc_out[-600:]}"

    results: list[str] = []
    for workers in (1, 4):
        rs_cmd = [
            str(diodor),
            "-workers",
            str(workers),
            "-config",
            cfg_path.name,
            tla_path.name,
        ]
        rs_rc, rs_out, rs_dt = run_cmd(rs_cmd, tla_path.parent, timeout)
        if rs_rc is None:
            return False, f"TIMEOUT {tla_rel} (diodor w={workers} >{timeout}s)"
        rs_dist = parse_distinct(rs_out)
        if rs_rc != tlc_rc:
            return (
                False,
                f"EXIT MISMATCH {tla_rel} (w={workers}): diodor={rs_rc} vs tlc={tlc_rc}\n"
                f"--- diodor ---\n{rs_out[-600:]}\n--- tlc ---\n{tlc_out[-600:]}",
            )
        if tlc_rc == 0 and rs_dist != tlc_dist:
            return (
                False,
                f"DISTINCT MISMATCH {tla_rel} (w={workers}): diodor={rs_dist} vs tlc={tlc_dist}",
            )
        results.append(f"w{workers}={rs_dt:.2f}s")

    return (
        True,
        f"OK {tla_rel}: exit={tlc_rc} distinct={tlc_dist} tlc={tlc_dt:.2f}s {' '.join(results)}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples-dir", type=Path, required=True)
    parser.add_argument("--java", default="java")
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--diodor", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--expected-sha256",
        type=sha256_arg,
        default=None,
        help="Verify tla2tools.jar against an expected 64-hex SHA-256 digest",
    )
    args = parser.parse_args()

    if args.expected_sha256 is not None:
        verify_sha256(args.jar, args.expected_sha256)

    spec_root = args.examples_dir / "specifications"
    if not spec_root.is_dir():
        raise SystemExit(f"specifications/ not found under {args.examples_dir}")

    failures = 0
    for tla_rel, cfg_rel in CURATED_SPECS:
        ok, msg = check_spec(
            spec_root,
            tla_rel,
            cfg_rel,
            args.java,
            args.jar.resolve(),
            args.diodor.resolve(),
            args.timeout,
        )
        print(msg, flush=True)
        if not ok:
            failures += 1

    print(
        f"\nSummary: {len(CURATED_SPECS) - failures}/{len(CURATED_SPECS)} passed"
        f" (examples@{EXAMPLES_COMMIT[:12]})",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
