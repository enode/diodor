import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

// MIT requires the copyright and permission notice in every copy, and the
// third-party notices cover TLC-derived tables inside the crates. Each crate's
// copy must match the workspace root, which is the reviewed text.
export const NOTICE_FILES = ["LICENSE", "THIRD_PARTY_LICENSES.md"];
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
  for (const { name, manifest_path: manifestPath } of publishable) {
    const listed = runCargo(cwd, "package", "--list", "--locked", "--allow-dirty", "-p", name)
      .split("\n")
      .filter(Boolean);
    const files = new Set(listed);
    const missing = REQUIRED_FILES.filter((file) => !files.has(file));
    if (missing.length > 0) {
      violations.push(`${name} is missing ${missing.join(", ")}`);
    }
    for (const file of NOTICE_FILES.filter((notice) => files.has(notice))) {
      const shipped = readFileSync(join(dirname(manifestPath), file));
      if (!shipped.equals(readFileSync(join(metadata.workspace_root, file)))) {
        violations.push(`${name} ${file} differs from the workspace root ${file}`);
      }
    }
    // Integration tests load fixtures from the workspace root, so they cannot
    // compile from a published archive.
    const tests = listed.filter((path) => path.startsWith("tests/"));
    if (tests.length > 0) {
      const more = tests.length > 1 ? ` and ${tests.length - 1} more under tests/` : "";
      violations.push(`${name} ships ${tests[0]}${more}`);
    }
  }
  return violations;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  try {
    const violations = checkPackageContents(process.cwd());
    if (violations.length > 0) {
      console.error("Publishable crate archives fail the package contents check:");
      for (const violation of violations) {
        console.error(`  ${violation}`);
      }
      console.error(
        "Link the root LICENSE and THIRD_PARTY_LICENSES.md into the crate directory, add a README.md, " +
          'and inherit exclude = ["/tests/"] from the workspace.',
      );
      process.exitCode = 1;
    } else {
      console.log(`Every publishable crate archive ships ${REQUIRED_FILES.join(", ")} and no tests/.`);
    }
  } catch (error) {
    console.error(`Package contents check failed: ${error.message}`);
    process.exitCode = 1;
  }
}
