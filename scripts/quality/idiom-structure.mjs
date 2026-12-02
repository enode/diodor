import { execFileSync } from "node:child_process";
import { join } from "node:path";
import { execWithInput } from "./process-input.mjs";

const FIXES = {
  longFunctions: "split the function along its phases",
  bareLoops: "add `// bound:` only with a real bound",
};
export const MAX_NEW_FILE_LINES = 800;
export const MAX_EXISTING_FILE_LINES = 1500;
export const MAX_LONG_FN_LINES = 70;
export const MAX_NEW_FN_LINES = 150;
const WORKER_CACHES_MODULE = /(?:^|\/)worker_caches(?:\.rs|\/mod\.rs)$/;
// idiom-syntax/src/main.rs parses scanned source without compiling or expanding it.
const TOOL = join(import.meta.dirname, "idiom-syntax");
const TARGET = join(import.meta.dirname, "../../target/idiom-syntax");
let built = false;

function parse(files) {
  if (!built) {
    execFileSync(
      "cargo",
      [
        "build",
        "--quiet",
        "--locked",
        "--manifest-path",
        join(TOOL, "Cargo.toml"),
        "--target-dir",
        TARGET,
      ],
      // From the tool, so rustup applies the repository toolchain.
      { cwd: TOOL, stdio: ["ignore", "ignore", "inherit"] },
    );
    built = true;
  }
  return JSON.parse(
    execWithInput(join(TARGET, "debug/idiom-syntax"), [], JSON.stringify(files), {
      encoding: "utf8",
      maxBuffer: 64 * 1024 * 1024,
    }),
  );
}

function productionOffsets(scan) {
  const result = new Set();
  let previous = 0;
  let bytes = 0;
  for (const offset of scan.offsets) {
    bytes += Buffer.byteLength(scan.source.slice(previous, offset));
    result.add(bytes);
    previous = offset;
  }
  return result;
}

function isWorkerCachesModule(file) {
  return WORKER_CACHES_MODULE.test(file.replaceAll("\\", "/"));
}

function countNonTestLines(scan) {
  if (scan.testFile || scan.source.length === 0) {
    return 0;
  }
  const { source, offsets, testRanges = [] } = scan;
  const lineStarts = [0];
  for (let i = 0; i < source.length; i++) {
    if (source.charCodeAt(i) === 10) {
      lineStarts.push(i + 1);
    }
  }
  const totalLines = source.endsWith("\n")
    ? lineStarts.length - 1
    : lineStarts.length;
  if (testRanges.length === 0) {
    return totalLines;
  }
  const lineOf = (offset) => {
    let lo = 0;
    let hi = lineStarts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (lineStarts[mid] <= offset) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    return lo + 1;
  };
  const testLines = new Set();
  for (const [start, end] of testRanges) {
    const first = lineOf(start);
    const last = Math.min(totalLines, lineOf(end));
    for (let line = first; line <= last; line++) {
      testLines.add(line);
    }
  }
  for (const offset of offsets) {
    testLines.delete(lineOf(offset));
  }
  return totalLines - testLines.size;
}

/** Adds syntax measures to the existing scanner's production files and tokens. */
export function addStructuralCounts(scans) {
  const entries = [...scans];
  const pending = entries.filter(([, scan]) => !scan.syntax);
  if (pending.length > 0) {
    const parsed = parse(
      pending.map(([path, scan]) => ({ path, source: scan.source })),
    );
    for (let i = 0; i < pending.length; i++) {
      pending[i][1].syntax = parsed[i];
    }
  }
  return new Map(
    entries.map(([file, scan]) => {
      const production = productionOffsets(scan);
      const sourceBytes = Buffer.from(scan.source);
      const lines = scan.source.split("\n");
      const boundLines = new Set();
      let previousComment = 0;
      let commentLine = 1;
      for (const comment of scan.comments) {
        commentLine +=
          scan.source.slice(previousComment, comment.offset).split("\n")
            .length - 1;
        previousComment = comment.offset;
        if (/^\/\/ bound: \S.*$/.test(comment.text)) {
          boundLines.add(commentLine);
        }
      }
      const counts = { ...scan.counts };
      if (isWorkerCachesModule(file)) {
        counts.strayGlobals = 0;
      }
      const details = [];
      const record = (pattern, node) => {
        counts[pattern]++;
        details.push({ pattern, file, ...node });
      };
      let maxFnLines = 0;
      let maxFn = undefined;
      const overCapFunctions = [];
      const overCapFnCounts = new Map();
      for (const fn of scan.syntax.functions) {
        if (!production.has(fn.offset)) {
          continue;
        }
        if (fn.lines > maxFnLines) {
          maxFnLines = fn.lines;
          maxFn = fn;
        }
        if (fn.lines > MAX_LONG_FN_LINES) {
          record("longFunctions", fn);
        }
        if (fn.lines > MAX_NEW_FN_LINES) {
          overCapFunctions.push(fn);
          overCapFnCounts.set(fn.name, (overCapFnCounts.get(fn.name) ?? 0) + 1);
        }
      }
      for (const loop of scan.syntax.loops) {
        if (!production.has(loop.offset)) {
          continue;
        }
        // A marker is a whole line above the loop, or a trailing header comment.
        // This is an annotation check, never a proof of termination.
        const above = lines[loop.line - 2] ?? "";
        const header = sourceBytes
          .subarray(loop.offset)
          .toString("utf8")
          .split("\n", 1)[0];
        if (
          !(
            boundLines.has(loop.line - 1) && /^\s*\/\/ bound: \S.*$/.test(above)
          ) &&
          !(
            boundLines.has(loop.line) &&
            /^loop[ \t]*(?:\{[ \t]*)?\/\/ bound: \S.*$/.test(header)
          )
        ) {
          record("bareLoops", loop);
        }
      }
      const fileMetrics = {
        displayPath: file,
        nonTestLines: countNonTestLines(scan),
        maxFnLines,
        maxFn,
        overCapFunctions,
        overCapFnCounts,
      };
      return [file, { ...scan, counts, details, fileMetrics }];
    }),
  );
}

export function compareStructuralFiles(measuredFiles, baseFiles, renames = new Map()) {
  if (!measuredFiles) {
    return [];
  }
  const base = baseFiles ?? new Map();
  const errors = [];
  for (const key of [...measuredFiles.keys()].toSorted()) {
    const now = measuredFiles.get(key);
    const before = base.get(renames.get(key) ?? key);
    if (!before) {
      if (now.nonTestLines > MAX_NEW_FILE_LINES) {
        errors.push(
          `${now.displayPath}: new production file has ${now.nonTestLines} non-test lines (max ${MAX_NEW_FILE_LINES} allowed); split into focused modules`,
        );
      }
    } else if (before.nonTestLines > MAX_EXISTING_FILE_LINES) {
      if (now.nonTestLines > before.nonTestLines) {
        errors.push(
          `${now.displayPath}: mega-file grew from ${before.nonTestLines} to ${now.nonTestLines} non-test lines (files > ${MAX_EXISTING_FILE_LINES} lines may not grow); extract into focused modules`,
        );
      }
    } else if (now.nonTestLines > MAX_EXISTING_FILE_LINES) {
      errors.push(
        `${now.displayPath}: file crossed ${MAX_EXISTING_FILE_LINES} non-test lines (${before.nonTestLines} -> ${now.nonTestLines}); split into focused modules`,
      );
    }

    if (
      before &&
      before.maxFnLines > MAX_LONG_FN_LINES &&
      now.maxFnLines > before.maxFnLines
    ) {
      errors.push(
        `${now.displayPath}:${now.maxFn.line}: max function length rose from ${before.maxFnLines} to ${now.maxFnLines} lines (\`${now.maxFn.name}\`); ${FIXES.longFunctions}`,
      );
    }

    if (now.overCapFunctions.length > 0) {
      const byName = new Map();
      for (const fn of now.overCapFunctions) {
        const list = byName.get(fn.name) ?? [];
        list.push(fn);
        byName.set(fn.name, list);
      }
      for (const [name, fns] of byName) {
        const allowed = before?.overCapFnCounts.get(name) ?? 0;
        if (fns.length > allowed) {
          const excess = fns
            .toSorted((a, b) => b.lines - a.lines)
            .slice(0, fns.length - allowed);
          for (const fn of excess) {
            errors.push(
              `${now.displayPath}:${fn.line}: new function \`${fn.name}\` has ${fn.lines} lines (max ${MAX_NEW_FN_LINES} allowed); ${FIXES.longFunctions}`,
            );
          }
        }
      }
    }
  }
  return errors;
}

export function structuralDiagnostics(measured, pattern) {
  if (!FIXES[pattern]) {
    return [];
  }
  let details = (measured.structuralDetails ?? []).filter(
    (item) => item.pattern === pattern,
  );
  if (pattern === "longFunctions") {
    details = details.toSorted((a, b) => b.lines - a.lines).slice(0, 10);
  }
  return details.map(
    (item) =>
      `${item.file}:${item.line}: ${item.name ?? "loop"}${item.lines ? ` (${item.lines} lines)` : ""}; ${FIXES[pattern]}`,
  );
}

export function structuralBaseline(base) {
  return [
    "Base totals by crate (long-functions / bare-loops)",
    ...Object.entries(base).map(
      ([crate, counts]) => `  ${crate}: ${counts.longFunctions} / ${counts.bareLoops}`,
    ),
  ];
}
