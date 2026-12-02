import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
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
    write("crates/tla-config/Cargo.toml", member("tla-config"));
    write("crates/tla-config/src/lib.rs", "");
    write("crates/tla-syntax/Cargo.toml", member("tla-syntax"));
    write("crates/tla-syntax/src/lib.rs", "");
    write("crates/tla-values/Cargo.toml", member("tla-values"));
    write("crates/tla-values/src/lib.rs", "");
    write(
      "crates/tla-eval/Cargo.toml",
      member(
        "tla-eval",
        'tla-syntax = { path = "../tla-syntax" }\ntla-values = { path = "../tla-values" }',
        'tla-config = { path = "../tla-config" }',
      ),
    );
    write("crates/tla-eval/src/lib.rs", "");
    // diodor depending on lower layers must pass cleanly.
    write(
      "crates/checker/Cargo.toml",
      member(
        "diodor",
        'tla-config = { path = "../tla-config" }\ntla-eval = { path = "../tla-eval" }',
      ),
    );
    write("crates/checker/src/lib.rs", "");
    assert.equal(cargo(["generate-lockfile"]).status, 0);
    assert.deepEqual(checkWorkspaceDag(root), []);

    // Leaf crate depending on another workspace crate must fail.
    write(
      "crates/tla-syntax/Cargo.toml",
      member("tla-syntax", 'tla-config = { path = "../tla-config" }'),
    );
    assert.equal(cargo(["generate-lockfile"]).status, 0);
    assert.deepEqual(checkWorkspaceDag(root), [
      "tla-syntax -> tla-config (allowed: none)",
    ]);

    // tla-eval depending on tla-config as a normal dep must fail.
    write("crates/tla-syntax/Cargo.toml", member("tla-syntax"));
    write(
      "crates/tla-eval/Cargo.toml",
      member(
        "tla-eval",
        'tla-config = { path = "../tla-config" }\ntla-syntax = { path = "../tla-syntax" }\ntla-values = { path = "../tla-values" }',
      ),
    );
    assert.equal(cargo(["generate-lockfile"]).status, 0);
    assert.deepEqual(checkWorkspaceDag(root), [
      "tla-eval -> tla-config (allowed: tla-syntax, tla-values)",
    ]);

    // Unregistered workspace crate must fail.
    write(
      "crates/tla-eval/Cargo.toml",
      member(
        "tla-eval",
        'tla-syntax = { path = "../tla-syntax" }\ntla-values = { path = "../tla-values" }',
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
