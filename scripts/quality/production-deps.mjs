import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";

const shippedPackage = "diodor";
const shippedTarget = "x86_64-unknown-linux-gnu";
const testTools = ["arbitrary", "criterion", "libfuzzer-sys", "proptest"];

export const WORKSPACE_DAG = {
  "diodor-config": new Set(),
  "diodor-syntax": new Set(),
  "diodor-values": new Set(),
  "diodor-temporal": new Set(),
  "diodor-search": new Set(),
  "diodor-eval": new Set(["diodor-syntax", "diodor-values"]),
  "diodor-order": new Set(["diodor-config", "diodor-syntax", "diodor-values"]),
  "diodor-model": new Set([
    "diodor-config",
    "diodor-eval",
    "diodor-syntax",
    "diodor-temporal",
    "diodor-values",
  ]),
  "diodor": new Set([
    "diodor-config",
    "diodor-eval",
    "diodor-model",
    "diodor-order",
    "diodor-search",
    "diodor-syntax",
    "diodor-temporal",
    "diodor-values",
  ]),
};

function runCargo(cwd, ...args) {
  return execFileSync("cargo", args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
}

function readWorkspacePackages(cwd) {
  const metadata = JSON.parse(
    runCargo(cwd, "metadata", "--locked", "--no-deps", "--format-version=1"),
  );
  const members = new Set(metadata.workspace_members);
  const workspace = metadata.packages.filter(({ id }) => members.has(id));
  if (workspace.length !== members.size || !workspace.some(({ name }) => name === shippedPackage)) {
    throw new Error(`Workspace metadata must include the shipped package ${shippedPackage}`);
  }
  return workspace;
}

export function checkWorkspaceDag(cwd) {
  const workspace = readWorkspacePackages(cwd);
  const workspaceNames = new Set(workspace.map(({ name }) => name));
  const violations = [];
  for (const pkg of workspace.toSorted((a, b) => a.name.localeCompare(b.name))) {
    const allowed = WORKSPACE_DAG[pkg.name];
    if (!allowed) {
      violations.push(
        `Unregistered workspace crate ${pkg.name}: add it to WORKSPACE_DAG in scripts/quality/production-deps.mjs`,
      );
      continue;
    }
    const normalInternal = [
      ...new Set(
        pkg.dependencies
          .filter(({ kind, name }) => (kind === null || kind === undefined) && workspaceNames.has(name))
          .map(({ name }) => name),
      ),
    ].toSorted();
    for (const dep of normalInternal) {
      if (!allowed.has(dep)) {
        const expected = [...allowed].toSorted().join(", ") || "none";
        violations.push(`${pkg.name} -> ${dep} (allowed: ${expected})`);
      }
    }
  }
  return violations;
}

export function checkProductionDependencies(cwd) {
  const workspace = readWorkspacePackages(cwd);

  const declared = workspace.flatMap(({ dependencies }) => dependencies);
  const nonDev = new Set(declared.filter(({ kind }) => kind !== "dev").map(({ name }) => name));
  const testOnly = new Set([
    ...declared.filter(({ kind, name }) => kind === "dev" && !nonDev.has(name)).map(({ name }) => name),
    ...testTools,
  ]);

  const tree = runCargo(
    cwd,
    "tree", "--locked", "-p", shippedPackage, "--target", shippedTarget,
    "--edges", "normal", "--prefix", "none", "--format", "{p}",
  );
  const packages = tree.trim().split("\n").map((line) => line.trim().split(/\s+/, 1)[0]);
  if (packages[0] !== shippedPackage) {
    throw new Error(`Missing shipped dependency tree for ${shippedPackage}`);
  }
  const shipped = new Set(packages);
  return [...testOnly].filter((name) => shipped.has(name)).sort();
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  try {
    const failures = checkProductionDependencies(process.cwd());
    const dagViolations = checkWorkspaceDag(process.cwd());
    if (failures.length > 0) {
      console.error(`Test-only crates reach ${shippedPackage} on ${shippedTarget}: ${failures.join(", ")}`);
      console.error(`Run cargo tree --locked -p ${shippedPackage} --target ${shippedTarget} -e normal for the dependency paths.`);
      process.exitCode = 1;
    } else {
      console.log(`No test-only crates reach ${shippedPackage} on ${shippedTarget}.`);
    }
    if (dagViolations.length > 0) {
      console.error("Workspace crate dependency DAG violations:");
      for (const violation of dagViolations) {
        console.error(`  ${violation}`);
      }
      process.exitCode = 1;
    } else {
      console.log("Workspace crate dependency DAG is valid.");
    }
  } catch (error) {
    console.error(`Production dependency check failed: ${error.message}`);
    process.exitCode = 1;
  }
}
