import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { checkPackageContents } from "./package-contents.mjs";
import { checkProductionDependencies, checkWorkspaceDag } from "./production-deps.mjs";

const repo = join(import.meta.dirname, "../..");

function fixture(run) {
  const root = mkdtempSync(join(tmpdir(), "rust-quality-"));
  try {
    const write = (path, data) => {
      mkdirSync(dirname(join(root, path)), { recursive: true });
      writeFileSync(join(root, path), data);
    };
    for (const file of ["Cargo.toml", "clippy.toml", "rust-toolchain.toml"]) {
      copyFileSync(join(repo, file), join(root, file));
    }
    const manifest = `[package]
name = "diodor"
version = "0.0.0"
edition.workspace = true
rust-version.workspace = true

[lints]
workspace = true
`;
    write("crates/checker/Cargo.toml", manifest);
    const cargo = (args, env = {}) => {
      const result = spawnSync("cargo", args, {
        cwd: root,
        encoding: "utf8",
        env: { ...process.env, CARGO_TARGET_DIR: join(root, "target"), ...env },
        stdio: ["ignore", "pipe", "pipe"],
      });
      assert.ifError(result.error);
      return result;
    };
    return run({ cargo, manifest, root, write });
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

test("strict Clippy and rustdoc accept clean code and fail on plain warnings", () => {
  fixture(({ cargo, write }) => {
    const path = "crates/checker/src/lib.rs";
    write(path, "//! Fixture API.\n\n/// Returns one.\n#[must_use]\npub const fn one() -> u32 { 1 }\n");
    assert.equal(cargo(["generate-lockfile"]).status, 0);
    const clippy = () => cargo([
      "clippy", "--locked", "--workspace", "--all-targets", "--all-features", "--", "-D", "warnings",
    ]);
    const docs = () => cargo([
      "doc", "--locked", "--workspace", "--all-features", "--no-deps",
    ], { RUSTDOCFLAGS: "-D warnings" });
    for (const result of [clippy(), docs()]) {
      assert.equal(result.status, 0, result.stderr);
    }

    write(path, "//! Fixture API.\n\npub const fn one() -> u32 { 1 }\n");
    const missingDocs = clippy();
    assert.notEqual(missingDocs.status, 0, missingDocs.stderr);
    assert.match(missingDocs.stderr, /missing documentation for a function/);

    write(path, "//! Fixture API.\n\n/// See [`MissingItem`].\n#[must_use]\npub const fn one() -> u32 { 1 }\n");
    const brokenLink = docs();
    assert.notEqual(brokenLink.status, 0, brokenLink.stderr);
    assert.match(brokenLink.stderr, /unresolved link to `MissingItem`/);
  });
});

test("the locked shipped graph rejects a dev-only dependency reached through a normal edge", () => {
  fixture(({ cargo, manifest, root, write }) => {
    write("crates/checker/src/main.rs", "fn main() {}\n");
    write("crates/checker/Cargo.toml", manifest + `
[dependencies]
bridge = { path = "../../bridge" }

[dev-dependencies]
helper = { path = "../../helper" }
`);
    const pkg = (name) => `[package]\nname = "${name}"\nversion = "0.0.0"\nedition = "2024"\n\n[workspace]\n`;
    write("Cargo.toml", readFileSync(join(root, "Cargo.toml"), "utf8").replace(
      "[workspace]", '[workspace]\nexclude = ["bridge", "helper"]',
    ));
    write("helper/Cargo.toml", pkg("helper"));
    write("helper/src/lib.rs", "");
    write("bridge/Cargo.toml", pkg("bridge"));
    write("bridge/src/lib.rs", "");
    const baseline = cargo(["generate-lockfile"]);
    assert.equal(baseline.status, 0, baseline.stderr);
    assert.deepEqual(checkProductionDependencies(root), []);

    write("bridge/Cargo.toml", pkg("bridge") + '\n[dependencies]\nhelper = { path = "../helper" }\n');
    assert.throws(() => checkProductionDependencies(root), /lock file/);
    const updated = cargo(["generate-lockfile"]);
    assert.equal(updated.status, 0, updated.stderr);
    assert.deepEqual(checkProductionDependencies(root), ["helper"]);
  });
});

test("workspace crate dependency DAG enforces leaf crates and layer boundaries", () => {
  fixture(({ cargo, root, write }) => {
    const member = (name, deps = "", devDeps = "") => `[package]
name = "${name}"
version = "0.0.0"
edition.workspace = true
rust-version.workspace = true

${deps ? `[dependencies]\n${deps}\n` : ""}${devDeps ? `[dev-dependencies]\n${devDeps}\n` : ""}`;
    write("crates/diodor-config/Cargo.toml", member("diodor-config"));
    write("crates/diodor-config/src/lib.rs", "");
    write("crates/diodor-syntax/Cargo.toml", member("diodor-syntax"));
    write("crates/diodor-syntax/src/lib.rs", "");
    write("crates/diodor-values/Cargo.toml", member("diodor-values"));
    write("crates/diodor-values/src/lib.rs", "");
    write(
      "crates/diodor-eval/Cargo.toml",
      member(
        "diodor-eval",
        'diodor-syntax = { path = "../diodor-syntax" }\ndiodor-values = { path = "../diodor-values" }',
        'diodor-config = { path = "../diodor-config" }',
      ),
    );
    write("crates/diodor-eval/src/lib.rs", "");
    // diodor depending on lower layers must pass cleanly.
    write(
      "crates/checker/Cargo.toml",
      member(
        "diodor",
        'diodor-config = { path = "../diodor-config" }\ndiodor-eval = { path = "../diodor-eval" }',
      ),
    );
    write("crates/checker/src/lib.rs", "");
    assert.equal(cargo(["generate-lockfile"]).status, 0);
    assert.deepEqual(checkWorkspaceDag(root), []);

    // Leaf crate depending on another workspace crate must fail.
    write(
      "crates/diodor-syntax/Cargo.toml",
      member("diodor-syntax", 'diodor-config = { path = "../diodor-config" }'),
    );
    assert.equal(cargo(["generate-lockfile"]).status, 0);
    assert.deepEqual(checkWorkspaceDag(root), [
      "diodor-syntax -> diodor-config (allowed: none)",
    ]);

    // diodor-eval depending on diodor-config as a normal dep must fail.
    write("crates/diodor-syntax/Cargo.toml", member("diodor-syntax"));
    write(
      "crates/diodor-eval/Cargo.toml",
      member(
        "diodor-eval",
        'diodor-config = { path = "../diodor-config" }\ndiodor-syntax = { path = "../diodor-syntax" }\ndiodor-values = { path = "../diodor-values" }',
      ),
    );
    assert.equal(cargo(["generate-lockfile"]).status, 0);
    assert.deepEqual(checkWorkspaceDag(root), [
      "diodor-eval -> diodor-config (allowed: diodor-syntax, diodor-values)",
    ]);

    // Unregistered workspace crate must fail.
    write(
      "crates/diodor-eval/Cargo.toml",
      member(
        "diodor-eval",
        'diodor-syntax = { path = "../diodor-syntax" }\ndiodor-values = { path = "../diodor-values" }',
      ),
    );
    write("crates/tla-mystery/Cargo.toml", member("tla-mystery"));
    write("crates/tla-mystery/src/lib.rs", "");
    assert.equal(cargo(["generate-lockfile"]).status, 0);
    const unknown = checkWorkspaceDag(root);
    assert.equal(unknown.length, 1);
    assert.match(unknown[0], /Unregistered workspace crate tla-mystery/);
  });
});

test("every publishable crate archive ships the licence, third-party notices and a README", () => {
  fixture(({ cargo, manifest, root, write }) => {
    write("crates/checker/src/lib.rs", "");
    assert.equal(cargo(["generate-lockfile"]).status, 0);
    assert.deepEqual(checkPackageContents(root), [
      "diodor is missing LICENSE, README.md, THIRD_PARTY_LICENSES.md",
    ]);

    // Crates link the root files; Cargo packages the link targets.
    write("LICENSE", "MIT License\n");
    write("THIRD_PARTY_LICENSES.md", "# Third-Party Licenses\n");
    symlinkSync("../../LICENSE", join(root, "crates/checker/LICENSE"));
    symlinkSync("../../THIRD_PARTY_LICENSES.md", join(root, "crates/checker/THIRD_PARTY_LICENSES.md"));
    assert.deepEqual(checkPackageContents(root), ["diodor is missing README.md"]);

    write("crates/checker/README.md", "# diodor\n");
    assert.deepEqual(checkPackageContents(root), []);

    // Integration tests load workspace fixtures that the archive does not carry.
    write("crates/checker/tests/smoke.rs", "#[test]\nfn smoke() {}\n");
    assert.deepEqual(checkPackageContents(root), ["diodor ships tests/smoke.rs"]);
    write("crates/checker/Cargo.toml", manifest.replace("[lints]", 'exclude = ["/tests/"]\n\n[lints]'));
    assert.deepEqual(checkPackageContents(root), []);

    // A notice that exists but differs from the workspace root does not count.
    rmSync(join(root, "crates/checker/LICENSE"));
    write("crates/checker/LICENSE", "");
    assert.deepEqual(checkPackageContents(root), [
      "diodor LICENSE differs from the workspace root LICENSE",
    ]);

    // A crate that is never published needs none of them.
    rmSync(join(root, "crates/checker/LICENSE"));
    write("crates/checker/Cargo.toml", manifest.replace("[lints]", "publish = false\n\n[lints]"));
    assert.deepEqual(checkPackageContents(root), []);
  });
});
