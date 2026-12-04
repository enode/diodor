import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";

// MIT requires the copyright and permission notice in every copy, and the
// third-party notices cover TLC-derived tables and fixtures inside the crates.
export const REQUIRED_FILES = ["LICENSE", "README.md", "THIRD_PARTY_LICENSES.md"];

function runCargo(cwd, ...args) {
  return execFileSync("cargo", args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
}

export function checkPackageContents(cwd) {
  const metadata = JSON.parse(
    runCargo(cwd, "metadata", "--locked", "--no-deps", "--format-version=1"),
  );
  const members = new Set(metadata.workspace_members);
  const publishable = metadata.packages
    .filter(({ id, publish }) => members.has(id) && !(Array.isArray(publish) && publish.length === 0))
    .toSorted((a, b) => a.name.localeCompare(b.name));
  const violations = [];
  for (const { name } of publishable) {
    const listed = new Set(
      runCargo(cwd, "package", "--list", "--locked", "--allow-dirty", "-p", name).split("\n"),
    );
    const missing = REQUIRED_FILES.filter((file) => !listed.has(file));
    if (missing.length > 0) {
      violations.push(`${name} is missing ${missing.join(", ")}`);
    }
  }
  return violations;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  try {
    const violations = checkPackageContents(process.cwd());
    if (violations.length > 0) {
      console.error("Publishable crate archives are missing required files:");
      for (const violation of violations) {
        console.error(`  ${violation}`);
      }
      console.error("Link the root LICENSE and THIRD_PARTY_LICENSES.md into the crate directory and add a README.md.");
      process.exitCode = 1;
    } else {
      console.log(`Every publishable crate archive ships ${REQUIRED_FILES.join(", ")}.`);
    }
  } catch (error) {
    console.error(`Package contents check failed: ${error.message}`);
    process.exitCode = 1;
  }
}
