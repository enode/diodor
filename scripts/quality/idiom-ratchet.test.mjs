import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import {
  closeSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import {
  compare,
  emptyCounts,
  scanCrates,
  scanSource,
} from "./idiom-ratchet.mjs";

function counts(overrides) {
  return { ...emptyCounts(), ...overrides };
}

function fixture(files) {
  const root = mkdtempSync(join(tmpdir(), "idiom-ratchet-"));
  for (const [path, source] of Object.entries(files)) {
    mkdirSync(dirname(join(root, path)), { recursive: true });
    writeFileSync(join(root, path), source);
  }
  return root;
}

function withFixture(files, run) {
  const root = fixture(files);
  try {
    return run(root);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const CHECKER = join(import.meta.dirname, "idiom-ratchet.mjs");
const DEBT = "pub fn f() -> Result<(), String> { Ok(()) }\n";

function withGitFixture(run) {
  return withFixture(
    {
      "crates/demo/src/lib.rs": DEBT,
      "crates/demo/src/unit_tests.rs": DEBT,
      "crates/demo/src/tests.rs": '#[path = "support.rs"] mod support;',
      "crates/demo/src/support.rs": DEBT,
    },
    (root) => {
      const git = (...args) =>
        execFileSync("git", args, {
          cwd: root,
          encoding: "utf8",
          stdio: ["ignore", "pipe", "pipe"],
        });
      git("init", "--quiet", "--initial-branch=main");
      git("config", "user.name", "Ratchet test");
      git("config", "user.email", "ratchet@example.invalid");
      const commit = () => {
        git("add", "-A", "--", "crates");
        git("commit", "--quiet", "--no-gpg-sign", "-m", "Fixture");
      };
      commit();
      git("update-ref", "refs/remotes/origin/main", "HEAD");
      const check = (env = {}, args = []) => {
        const stdout = join(root, "stdout");
        const stderr = join(root, "stderr");
        const out = openSync(stdout, "w");
        const err = openSync(stderr, "w");
        try {
          const result = spawnSync(process.execPath, [CHECKER, ...args], {
            cwd: root,
            env: { ...process.env, GITHUB_ACTIONS: "", ...env },
            stdio: ["ignore", out, err],
          });
          assert.ifError(result.error);
          return { ...result, stdout: readFileSync(stdout, "utf8"), stderr: readFileSync(stderr, "utf8") };
        } finally {
          closeSync(out);
          closeSync(err);
        }
      };
      return run({ root, git, commit, check });
    },
  );
}

test("counts each pattern once", () => {
  const source = `
    #[expect(clippy::cast_possible_truncation, clippy::too_many_lines, reason = "clippy::not_this")]
    #![allow(clippy::module_name_repetitions)]
    pub struct Window { pub start_ms: f64, pub count: u32 }
    type Plain = Result<(), String>;
    type Array = Result<[u8; N], String>;
    type NestedArray = Result<[(u8, u16); N], String>;
    fn parse(value: serde_json::Value) -> Result<Vec<Box<dyn Fn() -> u8>>, String> {
        let n = value.as_u64().expect("number") as usize;
        if (n as f64).is_nan() { return Ok(vec![]); }
        let _ = f64::NAN;
        let _ = value.as_str().unwrap();
        if n == 0 { panic!("empty"); }
        Ok(vec![])
    }
  `;
  assert.deepEqual(
    scanSource(source).counts,
    counts({
      stringErrors: 4,
      numericCasts: 2,
      lintSuppressions: 3,
      floatEpochMs: 1,
      nanSentinels: 2,
      expects: 1,
      unwraps: 1,
      panics: 1,
      untypedJson: 1,
    }),
  );
});

test("counts unwrap calls and panic macros in production code only", () => {
  const source = `
    // x.unwrap(); panic!("comment")
    const S: &str = "x.unwrap() panic!(";
    fn live(x: Option<u8>, r: Result<u8, E>) -> u8 {
        if x.is_none() { std::panic!("no value"); }
        if r.is_err() { panic! { "braced" } }
        x.unwrap_or(0) + x.unwrap_or_default() + r.unwrap_or_else(|_| 0) + x.unwrap()
    }
    fn unwrap(self) {}
    fn guarded() { let _ = std::panic::catch_unwind(|| ()); }
    #[cfg(test)]
    mod tests {
        #[test] #[should_panic] fn t() { Some(1).unwrap(); panic!("test"); }
    }
    #[test] fn bare() { None::<u8>.unwrap(); panic!("bare test"); }
  `;
  assert.deepEqual(
    scanSource(source).counts,
    counts({ unwraps: 1, panics: 2 }),
  );
});

test("turning an unwrap into an expect still fails the gate", () => {
  const base = {
    "checker": counts({ unwraps: 1, expects: 1 }),
  };
  const measured = {
    "checker": counts({ expects: 2 }),
  };
  assert.deepEqual(compare({ measured, base }).errors, [
    "workspace: .expect( rose from 1 to 2; remove the new occurrences",
  ]);
});

test("adding one unwrap or panic fails", () => {
  for (const [pattern, label] of [
    ["unwraps", ".unwrap("],
    ["panics", "panic!"],
  ]) {
    const base = { "checker": counts() };
    const measured = { "checker": counts({ [pattern]: 1 }) };
    assert.deepEqual(compare({ measured, base }).errors, [
      `workspace: ${label} rose from 0 to 1; remove the new occurrences`,
    ]);
  }
});

test("ignores comments, strings, characters and lifetimes", () => {
  const source = `
    // fn a() -> Result<(), String> { x.expect("y") as u8 }
    /* outer /* nested f64::NAN */ still a comment as u32 */
    const S: &str = "Result<(), String> as u64 .expect(";
    const R: &str = r#"serde_json::Value "as f64" .is_nan()"#;
    const C: char = '"';
    const B: u8 = b'"';
    fn keep<'a>(x: &'a str) -> Result<&'a str, String> { Ok(x) }
    const AFTER: &str = "x.expect(";
  `;
  assert.deepEqual(scanSource(source).counts, counts({ stringErrors: 1 }));
});

test("ignores items under a test-only cfg and counts the rest", () => {
  const source = `
    #[cfg(test)]
    #[expect(clippy::unwrap_used, reason = "tests")]
    mod tests {
        fn helper() -> Result<(), String> { Err(String::new()) }
        #[test] fn t() { helper().expect("ok"); }
    }
    #[cfg(all(test, feature = "database-reads"))]
    fn only_in_db_tests() -> Result<(), String> { Ok(()) }
    #[cfg(kani)]
    fn proof() { let _ = 1.0 as f32; }
    pub struct Row {
        #[cfg(test)]
        pub fixture_ms: f64,
        pub at_ms: f64,
    }
    #[cfg(any(test, feature = "bench"))]
    pub fn bench() -> Result<(), String> { Ok(()) }
    #[cfg(not(test))]
    pub fn production() -> Result<(), String> { Ok(()) }
  `;
  assert.deepEqual(
    scanSource(source).counts,
    counts({ stringErrors: 2, floatEpochMs: 1 }),
  );
});

test("quoted JSON keys are not typed millisecond bindings", () => {
  assert.deepEqual(
    scanSource(`
      let json = serde_json::json!({"at_ms": f64::from(1_u32), r#"end_ms"#: f64::NAN});
      fn live(at_ms: f64) { let end_ms: f64 = at_ms; }
    `).counts,
    counts({ floatEpochMs: 2, nanSentinels: 1 }),
  );
});

test("adding bare unit tests does not increase production debt", () => {
  const source = "fn live() {}";
  const baseline = withFixture({ "demo/src/lib.rs": source }, scanCrates);
  for (const attributes of [
    "#[test]",
    "#[ignore] #[test]",
    "#[test] #[should_panic]",
  ]) {
    const measured = withFixture(
      {
        "demo/src/lib.rs": `${source}
          mod checks {
            ${attributes}
            #[expect(clippy::too_many_lines)]
            fn smoke() { Some(()).expect("fixture"); let n = 300_u16 as u8; }
          }
        `,
      },
      scanCrates,
    );
    assert.deepEqual(measured, {});
    assert.deepEqual(compare({ measured, base: baseline }).errors, []);
  }
});

test("removing a bare unit test cannot offset new production debt", () => {
  const baseline = withFixture(
    {
      "demo/src/lib.rs": '#[test] fn smoke() { Some(()).expect("fixture"); }',
    },
    scanCrates,
  );
  const measured = withFixture(
    {
      "demo/src/lib.rs": 'fn live() { Some(()).expect("production"); }',
    },
    scanCrates,
  );
  assert.deepEqual(baseline, {});
  assert.deepEqual(measured.demo, counts({ expects: 1 }));
  assert.equal(compare({ measured, base: baseline }).errors.length, 1);
});

test("test-only functions and fields keep generic commas inside the item", () => {
  assert.deepEqual(
    scanSource(`
      #[cfg(test)]
      pub(crate) async unsafe fn helper<T, U>() -> Result<(), String> {
        Some(()).expect("ok"); Ok(())
      }
      struct Row {
        #[cfg(test)]
        fixture: Result<(), String>,
        #[cfg(test)]
        nested: Pair<u8, Result<(), String>>,
        at_ms: f64,
      }
      fn live() -> Result<(), String> { Some(()).expect("live"); Ok(()) }
    `).counts,
    counts({ stringErrors: 1, expects: 1, floatEpochMs: 1 }),
  );
});

test("test-only suppressions do not depend on attribute order", () => {
  for (const attributes of [
    "#[expect(clippy::too_many_arguments)] #[cfg(test)]",
    "#[cfg(test)] #[expect(clippy::too_many_arguments)]",
  ]) {
    assert.deepEqual(
      scanSource(
        `${attributes} fn helper() {} #[expect(clippy::too_many_lines)] fn live() {}`,
      ).counts,
      counts({ lintSuppressions: 1 }),
    );
  }
});

test("skips test files and every module a test-only declaration loads", () => {
  const measured = withFixture(
    {
      "demo/src/lib.rs": [
        "mod live;",
        "#[cfg(test)]\nmod helpers;",
        '#[cfg(test)]\n#[path = "oracle/reference.rs"]\nmod reference;',
        "#[cfg(test)]\nmod tests;",
        "#[cfg(kani)]\nmod kani_proofs;",
        "",
      ].join("\n"),
      "demo/src/live.rs": `${DEBT}#[cfg(test)]\nmod proptests;\n`,
      "demo/src/live/proptests.rs": DEBT,
      "demo/src/helpers.rs": `${DEBT}mod nested;\n`,
      "demo/src/helpers/nested.rs": DEBT,
      "demo/src/oracle/reference.rs": DEBT,
      "demo/src/tests.rs": DEBT,
      "demo/src/kani_proofs.rs": DEBT,
      "demo/src/shared/tests/support.rs": DEBT,
      "demo/src/shared/contract_tests.rs": DEBT,
    },
    (root) => scanCrates(root),
  );
  assert.deepEqual(measured, { demo: counts({ stringErrors: 1 }) });
});

test("inline test modules exclude debt and propagate their scope to external children", () => {
  for (const module of [
    `#[expect(clippy::too_many_lines)] #[cfg(test)] mod checks { ${DEBT} mod nested { mod helper; } }`,
    `#[expect(clippy::too_many_lines)] mod checks { #![cfg(test)] ${DEBT} mod nested { mod helper; } }`,
  ]) {
    const measured = withFixture(
      {
        "demo/src/lib.rs": `${module} mod live { #[expect(clippy::too_many_lines)] ${DEBT} }`,
        "demo/src/checks/nested/helper.rs": `${DEBT} mod child;`,
        "demo/src/checks/nested/helper/child.rs": DEBT,
      },
      (root) => scanCrates(root),
    );
    assert.deepEqual(measured, {
      demo: counts({ stringErrors: 1, lintSuppressions: 1 }),
    });
  }
});

test("a test helper cannot exclude a shared production file or its children", () => {
  const measured = withFixture(
    {
      "demo/src/lib.rs": "mod live; #[cfg(test)] mod helpers;",
      "demo/src/helpers.rs": '#[path = "live.rs"] mod shared;',
      "demo/src/live.rs": `${DEBT} mod child;`,
      "demo/src/live/child.rs": `${DEBT} mod grandchild;`,
      "demo/src/live/child/grandchild.rs": DEBT,
      "demo/src/child.rs": `${DEBT} mod grandchild;`,
      "demo/src/child/grandchild.rs": DEBT,
    },
    (root) => scanCrates(root),
  );
  assert.deepEqual(measured, { demo: counts({ stringErrors: 3 }) });
  assert.equal(
    compare({
      measured,
      base: { demo: counts() },
    }).errors.length,
    1,
  );
});

test("a production #[path] import from another crate keeps a test-only file's debt", () => {
  const files = {
    "a/src/lib.rs": "#[cfg(test)] mod shared;",
    "a/src/shared.rs": DEBT,
    "b/src/lib.rs": '#[path = "../../a/src/shared.rs"] pub mod shared;',
  };
  const measured = withFixture(files, (root) => scanCrates(root));
  assert.deepEqual(measured, { a: counts({ stringErrors: 1 }) });
  assert.equal(
    compare({
      measured,
      base: withFixture(
        { ...files, "b/src/lib.rs": "pub fn ok() {}" },
        (root) => scanCrates(root),
      ),
    }).errors.length,
    1,
  );
  assert.deepEqual(
    withFixture(
      {
        ...files,
        "b/src/lib.rs":
          '#[cfg(test)] #[path = "../../a/src/shared.rs"] mod shared;',
      },
      (root) => scanCrates(root),
    ),
    {},
  );
});

test("a production #[path] module with restricted visibility keeps a shared test file's debt", () => {
  for (const visibility of ["pub(self)", "pub(in crate)", "pub(crate)"]) {
    const files = {
      "demo/src/lib.rs": `#[cfg(test)] mod support;\n#[path = "support.rs"] ${visibility} mod live;`,
      "demo/src/support.rs": DEBT,
    };
    const measured = withFixture(files, (root) => scanCrates(root));
    assert.deepEqual(measured, { demo: counts({ stringErrors: 1 }) });
    assert.equal(
      compare({
        measured,
        base: withFixture(
          { ...files, "demo/src/lib.rs": "#[cfg(test)] mod support;" },
          (root) => scanCrates(root),
        ),
      }).errors.length,
      1,
    );
  }
});

test("inline module #[path] directories resolve their children", () => {
  const files = {
    "demo/src/lib.rs": `#[cfg(test)] #[path = "thread_files"] mod thread { #[path = "tls.rs"] mod local_data; mod other; }\nmod live { #[path = "live.rs"] mod inner; }`,
    "demo/src/thread_files/tls.rs": DEBT,
    "demo/src/thread_files/other.rs": DEBT,
    "demo/src/live/live.rs": DEBT,
  };
  assert.deepEqual(
    withFixture(files, (root) => scanCrates(root)),
    { demo: counts({ stringErrors: 1 }) },
  );
});


test("a test-only import of the library root keeps the library's debt", () => {
  const measured = withFixture(
    {
      "demo/src/lib.rs": DEBT,
      "demo/src/main.rs":
        'fn main() {}\n#[cfg(test)] #[path = "lib.rs"] mod library;',
    },
    (root) => scanCrates(root),
  );
  assert.deepEqual(measured, { demo: counts({ stringErrors: 1 }) });
});

test("a test-only import of a binary root keeps the binary's debt", () => {
  const measured = withFixture(
    {
      "demo/src/lib.rs": '#[cfg(test)] #[path = "bin/tool.rs"] mod tool;',
      "demo/src/bin/tool.rs": `fn main() {}\n${DEBT}`,
    },
    (root) => scanCrates(root),
  );
  assert.deepEqual(measured, { demo: counts({ stringErrors: 1 }) });
});

test("a production module whose file name looks like a test still counts", () => {
  const measured = withFixture(
    { "demo/src/lib.rs": "mod tests;", "demo/src/tests.rs": DEBT },
    (root) => scanCrates(root),
  );
  assert.deepEqual(measured, { demo: counts({ stringErrors: 1 }) });
});

test("an unreached file named like a test stays excluded", () => {
  const measured = withFixture(
    { "demo/src/lib.rs": "", "demo/src/orphan_tests.rs": DEBT },
    (root) => scanCrates(root),
  );
  assert.deepEqual(measured, {});
});

const CRATE = { "demo/src/lib.rs": `mod a;\n${DEBT}`, "demo/src/a.rs": DEBT };

test("a trailing generic comma preserves String error debt and fails the gate", () => {
  const baseline = withFixture(CRATE, (root) => scanCrates(root));
  const measured = withFixture(
    {
      ...CRATE,
      "demo/src/a.rs": `${DEBT}type Added = Result<Vec<(u8, u16)>, String,>;`,
    },
    (root) => scanCrates(root),
  );
  assert.equal(measured.demo.stringErrors, 3);
  assert.equal(compare({ measured, base: baseline }).errors.length, 1);
  assert.deepEqual(
    scanSource(
      "type A = Result<(), String,>; type B = Result<(), Vec<String>,>;",
    ).counts,
    counts({ stringErrors: 1 }),
  );
});

test("adding one Result<(), String> fails", () => {
  const baseline = withFixture(CRATE, (root) => scanCrates(root));
  const measured = withFixture(
    {
      ...CRATE,
      "demo/src/a.rs": `${DEBT}pub fn g() -> Result<(), String> { Ok(()) }\n`,
    },
    (root) => scanCrates(root),
  );
  assert.equal(measured.demo.stringErrors, 3);
  const result = compare({ measured, base: baseline });
  assert.equal(result.errors.length, 1);
  assert.match(
    result.errors[0],
    /workspace: Result<…, String> rose from 2 to 3/,
  );
  assert.deepEqual(result.deltas, [
    { key: "demo", pattern: "stringErrors", before: 2, now: 3 },
  ]);
});

test("removing one passes without a baseline file edit", () => {
  const baseline = withFixture(CRATE, (root) => scanCrates(root));
  const measured = withFixture(
    { ...CRATE, "demo/src/a.rs": "pub fn f() {}\n" },
    (root) => scanCrates(root),
  );
  assert.deepEqual(compare({ measured, base: baseline }).errors, []);
});


test("a new crate with added debt fails against the merge-base", () => {
  const base = { "checker": counts({ expects: 1 }) };
  const measured = { ...base, "reader": counts({ untypedJson: 1 }) };
  const { errors } = compare({ measured, base });
  assert.equal(errors.length, 1);
  assert.match(errors[0], /^workspace: serde_json::Value rose from 0 to 1/);
});

test("moving a file with debt into a new crate passes", () => {
  const base = withFixture({ "checker/src/queue.rs": DEBT }, (root) =>
    scanCrates(root),
  );
  const measured = withFixture(
    { "moved/src/lib.rs": DEBT },
    (root) => scanCrates(root),
  );
  const result = compare({ measured, base });
  assert.deepEqual(result.errors, []);
  assert.deepEqual(result.deltas, [
    { key: "checker", pattern: "stringErrors", before: 1, now: 0 },
    { key: "moved", pattern: "stringErrors", before: 0, now: 1 },
  ]);
});

test("renaming a large file across crates preserves its structural baseline", () => {
  const large = `${"const A: usize = 1;\n".repeat(900)}`;
  const mega = `${"const B: usize = 1;\n".repeat(1510)}`;
  const base = withFixture(
    { "old/src/large.rs": large, "old/src/mega.rs": mega },
    (root) => scanCrates(root),
  );
  const movedUnchanged = withFixture(
    { "renamed/src/large.rs": large, "renamed/src/mega.rs": mega },
    (root) => scanCrates(root),
  );
  const renames = new Map([
    ["renamed/src/large.rs", "old/src/large.rs"],
    ["renamed/src/mega.rs", "old/src/mega.rs"],
  ]);
  assert.deepEqual(compare({ measured: movedUnchanged, base, renames }).errors, []);

  const movedAndGrew = withFixture(
    {
      "renamed/src/large.rs": large,
      "renamed/src/mega.rs": `${mega}const C: usize = 2;\n`,
    },
    (root) => scanCrates(root),
  );
  const { errors } = compare({ measured: movedAndGrew, base, renames });
  assert.equal(errors.length, 1);
  assert.match(errors[0], /mega-file grew from 1510 to 1511/);
});

test("each pattern is bounded independently across the workspace", () => {
  for (const pattern of Object.keys(emptyCounts())) {
    const base = { demo: counts({ stringErrors: 2 }) };
    const measured = { added: counts({ [pattern]: 3 }) };
    assert.equal(compare({ measured, base }).errors.length, 1, pattern);
  }
});

test("CLI measures the git trees and needs no committed baseline", () => {
  withGitFixture(({ root, commit, check }) => {
    assert.equal(check().status, 0);
    writeFileSync(join(root, "crates/demo/src/lib.rs"), DEBT.repeat(2));
    commit();
    const result = check();
    assert.equal(result.status, 1, result.stderr);
    assert.match(
      result.stdout,
      /workspace: Result<…, String> rose from 1 to 2/,
    );
    assert.match(result.stdout, /demo  stringErrors: 1 -> 2 \(\+1\)/);
  });
});

test("CLI permits a move into a new crate and a subsequent debt removal", () => {
  withGitFixture(({ root, git, commit, check }) => {
    mkdirSync(join(root, "crates/moved/src"), { recursive: true });
    git("mv", "crates/demo/src/lib.rs", "crates/moved/src/lib.rs");
    commit();
    const moved = check();
    assert.equal(moved.status, 0, moved.stderr);
    assert.match(moved.stdout, /demo  stringErrors: 1 -> 0 \(-1\)/);
    assert.match(moved.stdout, /moved  stringErrors: 0 -> 1 \(\+1\)/);
    writeFileSync(
      join(root, "crates/moved/src/lib.rs"),
      "pub fn f() {}\n",
    );
    commit();
    const removed = check();
    assert.equal(removed.status, 0, removed.stderr);
    assert.match(removed.stdout, /demo  stringErrors: 1 -> 0 \(-1\)/);
  });
});

test("CLI carries structural file baselines across git crate renames", () => {
  const large = `${"const A: usize = 1;\n".repeat(900)}`;
  withGitFixture(({ root, git, commit, check }) => {
    writeFileSync(join(root, "crates/demo/src/large.rs"), large);
    commit();
    const base = git("rev-parse", "HEAD").trim();
    mkdirSync(join(root, "crates/renamed/src"), { recursive: true });
    git("mv", "crates/demo/src/large.rs", "crates/renamed/src/large.rs");
    commit();
    const moved = check({}, ["--base", base]);
    assert.equal(moved.status, 0, moved.stdout + moved.stderr);
  });
});

test("CLI compares with the merge-base rather than the main tip", () => {
  withGitFixture(({ root, git, commit, check }) => {
    git("checkout", "--quiet", "-b", "feature");
    writeFileSync(join(root, "crates/demo/src/lib.rs"), DEBT.repeat(2));
    commit();
    const feature = git("rev-parse", "HEAD").trim();
    git("checkout", "--quiet", "main");
    writeFileSync(join(root, "crates/demo/src/lib.rs"), DEBT.repeat(3));
    commit();
    git("update-ref", "refs/remotes/origin/main", "HEAD");
    git("checkout", "--quiet", feature);
    const result = check();
    assert.equal(result.status, 1, result.stderr);
    assert.match(result.stdout, /rose from 1 to 2/);
  });
});

test("CLI fails closed on missing git evidence and checker errors", () => {
  withGitFixture(({ root, git, commit, check }) => {
    assert.notEqual(check({}, ["--base", "not-a-commit"]).status, 0);
    git("update-ref", "-d", "refs/remotes/origin/main");
    assert.notEqual(check().status, 0);
    const base = git("rev-parse", "HEAD").trim();
    assert.equal(check({}, ["--base", base]).status, 0);
    rmSync(join(root, "crates"), { recursive: true });
    commit();
    assert.notEqual(check({}, ["--base", base]).status, 0);
  });
});

test("test-only cfg_attr suppressions are not production debt", () => {
  assert.deepEqual(
    scanSource(`
      #[cfg_attr(test, expect(clippy::float_cmp))]
      fn a() {}
      #[cfg_attr(not(test), expect(clippy::too_many_lines))]
      fn b() {}
    `).counts,
    counts({ lintSuppressions: 1 }),
  );
});

test("associated-type bindings in a test-only return type end at the body", () => {
  assert.deepEqual(
    scanSource(`
      #[cfg(test)]
      fn helper() -> impl Iterator<Item = u8> { std::iter::empty() }
      fn live() -> Result<(), String> { Ok(()) }
    `).counts,
    counts({ stringErrors: 1 }),
  );
});

test("test-only bindings end at their semicolon, not their first block", () => {
  assert.deepEqual(
    scanSource(`
      fn live() {
        #[cfg(test)]
        let _fixture = { Some(1) }.expect("fixture");
        #[cfg(test)]
        let _chosen = if ready() { Some(1) } else { None }.expect("chosen");
        #[cfg(test)]
        let Pair { a, b } = { pair() }.expect("pair");
        #[cfg(test)]
        let _parsed = parse::<u8, String>({ input() }).expect("parsed");
        Some(()).expect("live");
      }
      #[cfg(test)]
      const FIXTURE: u8 = { 1_u16 } as u8;
      #[cfg(test)]
      static SEED: u8 = { Some(1) }.expect("seed");
      #[cfg(test)]
      const fn helper() -> u8 { 1 }
      fn after() -> Result<(), String> { Some(()).expect("after"); Ok(()) }
    `).counts,
    counts({ stringErrors: 1, expects: 2 }),
  );
});

test("every integer and float cast target counts and fails the gate", () => {
  const targets = ["i8", "i16", "i32", "i64", "i128", "isize"].flatMap(
    (signed) => [signed, signed.replace("i", "u")],
  );
  const source = targets.map((t, i) => `const C${i}: ${t} = 1 as ${t};`);
  source.push("const F: f32 = 1 as f32 as f64 as f32;");
  assert.equal(
    scanSource(source.join("\n")).counts.numericCasts,
    targets.length + 3,
  );
  for (const target of ["i8", "i16", "i128", "u128"]) {
    const cast = `fn f(x: u8) { x as ${target}; }`;
    const measured = { demo: scanSource(cast).counts };
    assert.equal(measured.demo.numericCasts, 1, target);
    assert.equal(compare({ measured, base: {} }).errors.length, 1);
  }
});

test("test-only tuple fields and single-letter generic field types keep generic commas inside the field", () => {
  const measured = {
    demo: scanSource(`
    struct S(#[cfg(test)] std::collections::HashMap<u8, Result<(), String>>, u8);
    struct P(#[cfg(test)] pub T<u8, Result<(), String>>, u8);
    enum E { V(#[cfg(test)] Pair<u8, Result<(), String>>, u8) }
    struct Row {
      #[cfg(test)]
      alias: T<u8, Result<(), String>>,
      live: Result<(), String>,
    }
  `).counts,
  };
  assert.deepEqual(measured.demo, counts({ stringErrors: 1 }));
  const base = { demo: counts({ stringErrors: 1 }) };
  assert.equal(compare({ measured, base }).errors.length, 0);
});

test("test-only conditionals and match arms include else branches and expression suffixes", () => {
  assert.deepEqual(
    scanSource(`
    fn live(flag: bool) {
      #[cfg(test)] if flag {} else { Some(()).expect("else"); }
      #[cfg(test)] if flag {} else if flag {} else { Some(()).expect("else-if"); }
      Some(()).expect("production after if");
      match flag {
        #[cfg(test)] true => if flag { Some(()) } else { None }.expect("arm"),
        #[cfg(test)] false => { Some(()) }.expect("suffix"),
        _ => { Some(()).expect("production arm"); }
      }
      Some(()).expect("production after match");
    }
  `).counts,
    counts({ expects: 3 }),
  );
});

test("comparisons in test-only conditions, guards and literal fields do not open generics", () => {
  assert.deepEqual(
    scanSource(`
    fn live(count: u8, limit: u8, mut i: u8) {
      #[cfg(test)] if count < limit { check(); }
      Some(()).expect("after if");
      #[cfg(test)] while i < limit { i += 1; }
      Some(()).expect("after while");
      #[cfg(test)] if count > limit && i < limit { check(); }
      Some(()).expect("after mixed comparisons");
      #[cfg(test)] if Level::High < level() { check(); }
      Some(()).expect("after variant comparison");
      #[cfg(test)] if size_of::<Vec<u8>>() < 3 { check(); }
      Some(()).expect("after turbofish comparison");
      match count {
        #[cfg(test)] n if n < limit => check(),
        _ => { Some(()).expect("arm after guard"); }
      }
      let _row = Row { #[cfg(test)] fixture: count < limit, live: Some(()).expect("literal field") };
    }
    struct Row {
      #[cfg(test)]
      fixture: std::collections::HashMap<u8, Vec<Result<(), String>>>,
      live: Result<(), String>,
    }
  `).counts,
    counts({ expects: 7, stringErrors: 1 }),
  );
});

test("String errors with comparisons in grouped constant expressions still fail the gate", () => {
  const measured = {
    demo: scanSource(`
    type A = Result<[u8; if 1 < 2 { 1 } else { 2 }], String>;
    type B = Result<[u8; if 2 > 1 { 1 } else { 2 }], String,>;
    type C = Result<Array<{ if 1 < 2 { 1 } else { 2 } }>, String>;
    type D = Result<([u8; if 1 < 2 { 1 } else { 2 }], u8), String>;
  `).counts,
  };
  assert.equal(measured.demo.stringErrors, 4);
  assert.equal(compare({ measured, base: {} }).errors.length, 1);
});

test("test-only literal fields read comparisons and referenced field types read generics", () => {
  const measured = {
    demo: scanSource(`
    const N: u8 = 1;
    fn live(limit: u8) {
      let _row = Row { #[cfg(test)] fixture: N < limit, live: Some(()).expect("live") };
      let _pair = Pair { #[cfg(test)] fixture: Level::High < limit, live: Some(()).expect("variant") };
    }
    struct S(#[cfg(test)] &Pair<u8, Result<(), String>>, u8);
    struct R<'a>(#[cfg(test)] &'a mut Pair<u8, Result<(), String>>, u8);
    struct P(#[cfg(test)] *const Pair<u8, Result<(), String>>, u8);
    enum E { V { #[cfg(test)] fixture: &'static Pair<u8, Result<(), String>>, live: Result<(), String> } }
    fn param(#[cfg(test)] fixture: &Pair<u8, Result<(), String>>, live: Result<(), String>) {}
  `).counts,
  };
  assert.deepEqual(measured.demo, counts({ expects: 2, stringErrors: 2 }));
  const base = { demo: counts({ expects: 2, stringErrors: 2 }) };
  assert.equal(compare({ measured, base }).errors.length, 0);
});

test("f64 associated functions and constants in field values are not typed millisecond bindings", () => {
  const measured = {
    demo: scanSource(`
    fn live(chunk_duration_ms: u32, ends_at: f64, end_ms: f64) {
      let _grid = Grid { chunk_duration_ms: f64::from(chunk_duration_ms) };
      let _block = Block { to_ms: f64::min(ends_at, end_ms), from_ms: f64::MAX };
    }
  `).counts,
  };
  assert.deepEqual(measured.demo, counts({ floatEpochMs: 1 }));
  const base = { demo: counts({ floatEpochMs: 1 }) };
  assert.equal(compare({ measured, base }).errors.length, 0);
});

test("test-only loops and arms with struct patterns exclude their bodies", () => {
  const measured = {
    demo: scanSource(`
    fn live(pairs: Vec<Pair>, pair: Pair) {
      #[cfg(test)] for Pair { value } in pairs { value.expect("fixture"); }
      Some(()).expect("after for");
      #[cfg(test)] for &Pair { value } in &pairs { value.expect("fixture"); }
      Some(()).expect("after referenced for");
      match pair {
        #[cfg(test)] Pair { value } => value.expect("arm"),
        _ => { Some(()).expect("production arm"); }
      }
    }
  `).counts,
  };
  assert.deepEqual(measured.demo, counts({ expects: 3 }));
  assert.equal(
    compare({ measured, base: { demo: counts({ expects: 3 }) } }).errors.length,
    0,
  );
});

test("test-only arm values keep their commas inside the arm", () => {
  const measured = {
    demo: scanSource(`
    fn live(flag: bool, pair: Pair, x: u8) {
      match pair {
        #[cfg(test)] Pair::A => Result::<(), String>::Ok(()).expect("turbofish"),
        #[cfg(test)] Pair::B => Result::<Pair<u8, u8>, String>::Ok(pair()).expect("nested"),
        #[cfg(test)] Pair::C => <Pair<u8, u8> as Default>::default().expect("qualified"),
        #[cfg(test)] Pair::D => <Pair<u8, u8>>::make().expect("qualified without as"),
        #[cfg(test)] Pair::E => call(x as Pair<u8, u8>) + (x as a::Pair<u8, u8>).expect("group"),
        #[cfg(test)] Pair::F => x as Pair<u8, u8>,
        #[cfg(test)] Pair::G => |a, b| a.expect("closure"),
        #[cfg(test)] Pair::H => move |a: Pair<u8, u8>, b| a.expect("move closure"),
        #[cfg(test)] Pair::I => Row { a, b }.expect("struct value"),
        #[cfg(test)] Pair { value } if flag => value.expect("guard"),
        #[cfg(test)] Pair { value } | Other { value } if x < limit => value.expect("or guard"),
        _ => { Some(()).expect("production arm"); }
      }
    }
  `).counts,
  };
  assert.deepEqual(measured.demo, counts({ expects: 1 }));
  const base = { demo: counts({ expects: 1 }) };
  assert.equal(compare({ measured, base }).errors.length, 0);
});

test("test-only arms with nested blocks end at the block", () => {
  assert.deepEqual(
    scanSource(`
    fn live(pair: Pair, flag: bool) {
      match pair {
        #[cfg(test)] Pair::A => {
          if flag { x.expect("nested if"); } else { { y.expect("nested block"); } }
          match x { _ => { z.expect("nested match"); } }
          w.expect("after nested")
        }
        (a, b) => { Some(()).expect("tuple pattern"); }
        #[cfg(test)] Pair::B => if flag { x.expect("if"); } else if flag { y.expect("else if"); } else { z.expect("else"); }
        [a, b] => { Some(()).expect("slice pattern"); }
        #[cfg(test)] Pair::C => if let Row { value } = pair { value.expect("if let"); }
        &a => { Some(()).expect("reference pattern"); }
        #[cfg(test)] Pair::D => while let Row { value } = next() { value.expect("while let"); }
        -1 => { Some(()).expect("negative pattern"); }
        #[cfg(test)] Pair::E => for Row { value } in rows { value.expect("for"); }
        <T as Trait>::CONST => { Some(()).expect("qualified pattern"); }
        #[cfg(test)] Pair::F => unsafe { x.expect("unsafe") }
        ::path::CONST => { Some(()).expect("rooted pattern"); }
        #[cfg(test)] Pair::G => 'outer: loop { x.expect("label"); break 'outer; }
        | Pair::H => { Some(()).expect("leading pipe"); }
        #[cfg(test)] Pair::I => { x }.expect("block suffix"),
        #[cfg(test)] Pair::J => match flag { _ => Some(()) }?.expect("match suffix"),
        (c, d) => { Some(()).expect("after suffixes"); }
      }
    }
  `).counts,
    counts({ expects: 8 }),
  );
});

test("production arms after test-only arms still count and fail the gate", () => {
  const source = `
    fn live(a: u8, b: u8, limit: u8) -> u8 {
      match a {
        #[cfg(test)] 1 => a < b,
        2 => Some(a).expect("after comparison"),
        #[cfg(test)] 3 => 1 < limit,
        4 => Some(a).expect("after literal comparison"),
        #[cfg(test)] 5 => a > b,
        6 => Some(a).expect("after greater"),
        #[cfg(test)] 7 => a < b && b > a,
        8 => Some(a).expect("after both"),
        #[cfg(test)] 9 => a | b,
        10 => Some(a).expect("after bit or"),
        #[cfg(test)] 11 => a == b,
        12 => Some(a).expect("after equals"),
        #[cfg(test)] 13 => Row { a, b },
        14 => Some(a).expect("after struct"),
        #[cfg(not(test))] 15 => Some(a).expect("not test"),
        #[cfg(test)] _ => Some(a).expect("last test-only arm")
      }
    }
  `;
  const measured = { demo: scanSource(source).counts };
  assert.deepEqual(measured.demo, counts({ expects: 8 }));
  assert.equal(
    compare({ measured, base: { demo: counts({ expects: 7 }) } }).errors.length,
    1,
  );
});

test("test-only block statements end at the block and assignments keep their commas", () => {
  assert.deepEqual(
    scanSource(`
    fn live(p: &mut u8, flag: bool) {
      #[cfg(test)] { setup(); } (a, b).expect("after block");
      #[cfg(test)] for x in xs { x.expect("loop"); } *p = Some(1).expect("after loop");
      #[cfg(test)] loop { x.expect("loop"); } [a].first().expect("after loop body");
      #[cfg(test)] match flag { _ => {} } &a.expect("after match");
      #[cfg(test)] { Some(1) }.expect("suffix");
      #[cfg(test)] unsafe { x.expect("unsafe"); } -a.expect("after unsafe");
      #[cfg(test)] slot = make::<u8, u8>().expect("assignment");
      #[cfg(test)] slot = <Pair<u8, u8> as Default>::default().expect("qualified assignment");
      #[cfg(test)] slot = |a, b| a.expect("closure assignment");
      Some(()).expect("production");
    }
    enum E {
      #[cfg(test)] A = size_of::<Pair<u8, u8>>() as isize,
      B = 1 as isize,
    }
  `).counts,
    counts({ expects: 6, numericCasts: 1 }),
  );
});

test("test-only brace macro statements preserve following production statements", () => {
  for (const macro of [
    "println",
    "std::println",
    "::std::println",
    "r#println",
    "r#std::r#println",
  ]) {
    for (const statement of [
      "*out = 300_u16 as u8;",
      '(Some(())).expect("tuple");',
      '[Some(())][0].expect("array");',
      '&Some(()).expect("borrow");',
      '-Some(1).expect("negation");',
    ]) {
      const measured = {
        demo: scanSource(
          `fn f(out: &mut u8) { #[cfg(test)] ${macro}!{} ${statement} }`,
        ).counts,
      };
      assert.deepEqual(
        measured.demo,
        counts(
          statement.startsWith("*") ? { numericCasts: 1 } : { expects: 1 },
        ),
        `${macro}: ${statement}`,
      );
      assert.equal(
        compare({ measured, base: { demo: counts({}) } }).errors.length,
        1,
      );
    }
  }
});

test("test-only macro expressions keep their suffixes inside the excluded span", () => {
  assert.deepEqual(
    scanSource(`
      fn f() {
        #[cfg(test)] let value = make!{} * Some(1).expect("initializer");
        let pair = (#[cfg(test)] make!{} * Some(1).expect("tuple"), 0);
        let row = Row { #[cfg(test)] value: make!{}.expect("field"), live: 0 };
        match flag {
          #[cfg(test)] true => make!{}.expect("arm"),
          false => Some(()).expect("production"),
        }
      }
    `).counts,
    counts({ expects: 1 }),
  );
});

test("turbofish String errors in types and constructors fail the gate", () => {
  const baseline = withFixture(CRATE, (root) => scanCrates(root));
  const measured = withFixture(
    {
      ...CRATE,
      "demo/src/a.rs": `${DEBT}pub fn added() -> Result::<(), String> { Ok(()) }\n`,
    },
    (root) => scanCrates(root),
  );
  assert.equal(measured.demo.stringErrors, 3);
  assert.equal(compare({ measured, base: baseline }).errors.length, 1);
  assert.deepEqual(
    scanSource(
      "fn f(m: String) { let e = Result::<(), String>::Err(m); let o = Result::<(), Vec<String>>::Ok(()); }",
    ).counts,
    counts({ stringErrors: 1 }),
  );
});

test("test-only control flow with block-valued operands excludes its body", () => {
  const measured = {
    demo: scanSource(`
    fn live(value: Option<u8>, xs: Vec<u8>) {
      #[cfg(test)] while { refresh(); ready() } { value.expect("while"); }
      Some(()).expect("after while");
      #[cfg(test)] if { ready() } { value.expect("if"); } else { value.expect("else"); }
      Some(()).expect("after if");
      #[cfg(test)] if match value { Some(_) => true, None => false } { value.expect("match operand"); }
      Some(()).expect("after match operand");
      #[cfg(test)] for x in { xs.clone() } { x.expect("for"); }
      Some(()).expect("after for");
      #[cfg(test)] if ready() && { other() } { value.expect("and"); } else if { ready() } { value.expect("else if"); }
      Some(()).expect("after else if");
      #[cfg(test)] if let Some(v) = { value } { v.expect("if let"); }
      Some(()).expect("after if let");
      #[cfg(test)] for i in 0.. { value.expect("range"); }
      Some(()).expect("after range");
      #[cfg(test)] if xs.len() == 3 { value.expect("number"); }
      Some(()).expect("after number");
      #[cfg(test)] while c != 'a' { value.expect("char"); }
      Some(()).expect("after char");
      #[cfg(test)] match 0 { _ => value.expect("literal scrutinee") }
      Some(()).expect("after literal scrutinee");
    }
  `).counts,
  };
  assert.deepEqual(measured.demo, counts({ expects: 10 }));
  assert.equal(
    compare({ measured, base: { demo: counts({ expects: 10 }) } }).errors
      .length,
    0,
  );
});

function longFunction(lines = 71, name = "phase") {
  return `fn ${name}() {\n${"    step();\n".repeat(lines - 2)}}\n`;
}

for (const [measure, path, debt, fix] of [
  [
    "long-functions",
    "demo/src/lib.rs",
    longFunction(),
    /split the function along its phases/,
  ],
  [
    "bare-loops",
    "demo/src/lib.rs",
    "fn run() { loop { work(); } }\n",
    /add `\/\/ bound:` only with a real bound/,
  ],
]) {
  test(`${measure}: new debt fails with a location and a corrective action`, () => {
    withGitFixture(({ root, commit, check }) => {
      mkdirSync(dirname(join(root, "crates", path)), { recursive: true });
      writeFileSync(join(root, "crates", path), debt);
      commit();
      const result = check();
      assert.equal(result.status, 1, result.stdout + result.stderr);
      assert.match(result.stdout, new RegExp(`${measure} rose from 0 to 1`));
      assert.ok(result.stdout.includes(`crates/${path}:1`), result.stdout);
      assert.match(result.stdout, fix);
    });
  });

  test(`${measure}: unchanged, moved and reduced workspace debt passes`, () => {
    withGitFixture(({ root, git, commit, check }) => {
      const file = join(root, "crates", path);
      mkdirSync(dirname(file), { recursive: true });
      writeFileSync(file, debt);
      commit();
      git("update-ref", "refs/remotes/origin/main", "HEAD");
      assert.equal(check().status, 0);
      const target = path.replace(/^[^/]+/, "moved");
      mkdirSync(dirname(join(root, "crates", target)), {
        recursive: true,
      });
      git("mv", `crates/${path}`, `crates/${target}`);
      commit();
      assert.equal(check().status, 0);
      writeFileSync(join(root, "crates", target), "");
      commit();
      assert.equal(check().status, 0);
    });
  });
}

test("size uses signature through closing brace, including methods and default bodies", () => {
  withFixture(
    {
      "demo/src/lib.rs": [
        longFunction(70, "at_limit"),
        longFunction(71, "over_limit"),
        `impl Row { ${longFunction(71, "method")} }`,
        `trait RowContract { ${longFunction(71, "default_body")} fn declaration(); }`,
        `#[cfg(test)] ${longFunction(90, "test_only")}`,
        `mod proof { #![cfg(test)] ${longFunction(90, "proof_only")} }`,
      ].join("\n"),
    },
    (root) => {
      assert.equal(scanCrates(root).demo.longFunctions, 3);
    },
  );
});

test("loop annotations require an actual comment on the preceding line or header", () => {
  withFixture(
    {
      "demo/src/lib.rs": `fn work() {
    // bound: MAX_ATTEMPTS
    loop { break; }
    loop { // bound: rows.len()
      break;
    }
    loop { let text = "// bound: FAKE"; break; }
    loop { /* // bound: FAKE */ break; }
    // bound:
    loop { break; }
    #[cfg(test)] loop { break; }
    // A real break alone does not document the bound.
    loop { break; }
  }`,
    },
    (root) => {
      assert.equal(scanCrates(root).demo.bareLoops, 4);
    },
  );
});


test("a bound at the end of a loop body is not a header annotation", () => {
  withFixture(
    {
      "demo/src/lib.rs": `fn run() {
    loop { work(); break; } // bound: LIMIT
    'retry: loop { // bound: LIMIT
      break 'retry;
    }
  }`,
    },
    (root) => assert.equal(scanCrates(root).demo.bareLoops, 1),
  );
});


test("an increase reports only the ten longest functions with source locations", () => {
  withGitFixture(({ root, commit, check }) => {
    writeFileSync(
      join(root, "crates/demo/src/lib.rs"),
      Array.from({ length: 11 }, (_, index) =>
        longFunction(71 + index, `phase_${index}`),
      ).join("\n"),
    );
    commit();
    const result = check();
    assert.equal(result.status, 1, result.stdout + result.stderr);
    const diagnostics = result.stdout
      .split("\n")
      .filter((line) => line.includes("split the function along its phases"));
    assert.equal(diagnostics.length, 10);
    assert.match(diagnostics[0], /phase_10 \(81 lines\)/);
    assert.ok(
      diagnostics.every((line) =>
        /crates\/demo\/src\/lib.rs:\d+/.test(line),
      ),
    );
    assert.ok(!diagnostics.some((line) => line.includes("phase_0 ")));
  });
});

test("a reachable test-named module cannot add a reasoned Clippy expectation", () => {
  withGitFixture(({ root, commit, check }) => {
    writeFileSync(join(root, "crates/demo/src/lib.rs"), "mod unit_tests;\n");
    writeFileSync(join(root, "crates/demo/src/unit_tests.rs"), `
      #[expect(clippy::unwrap_used, reason = "fixture")]
      fn value(input: Option<u8>) -> u8 { input.unwrap() }
    `);
    commit();
    const result = check();
    assert.equal(result.status, 1, result.stdout + result.stderr);
    assert.match(result.stdout, /lint names rose from 0 to 1/);
    assert.match(result.stdout, /unwrap\( rose from 0 to 1/);
  });
});

test("a push uses event.before and fails closed when it is missing", () => {
  withGitFixture(({ root, git, commit, check }) => {
    const before = git("rev-parse", "HEAD").trim();
    writeFileSync(join(root, "crates/demo/src/lib.rs"), DEBT.repeat(2));
    commit();
    const head = git("rev-parse", "HEAD").trim();
    git("update-ref", "refs/remotes/origin/main", head);
    const event = join(root, "event.json");
    const env = {
      GITHUB_ACTIONS: "true", GITHUB_EVENT_NAME: "push",
      GITHUB_EVENT_PATH: event, GITHUB_SHA: head,
    };
    writeFileSync(event, JSON.stringify({ ref: "refs/heads/main", before, after: head }));
    const result = check(env);
    assert.equal(result.status, 1, result.stdout + result.stderr);
    assert.ok(result.stdout.includes(`${before} -> ${head}`), result.stdout);
    for (const missing of [undefined, "0".repeat(40), "1".repeat(40), head]) {
      writeFileSync(event, JSON.stringify({ ref: "refs/heads/main", before: missing, after: head }));
      const failed = check(env);
      assert.notEqual(failed.status, 0, failed.stdout);
      assert.match(failed.stderr, /push before/);
    }
  });
});

test("root-commit push (all-zero before), schedule, and workflow_dispatch succeed on a fresh repo", () => {
  withGitFixture(({ root, git, check }) => {
    const head = git("rev-parse", "HEAD").trim();
    const event = join(root, "event.json");
    writeFileSync(event, JSON.stringify({ ref: "refs/heads/main", before: "0".repeat(40), after: head }));
    const push = check({
      GITHUB_ACTIONS: "true",
      GITHUB_EVENT_NAME: "push",
      GITHUB_EVENT_PATH: event,
      GITHUB_SHA: head,
    });
    assert.equal(push.status, 0, push.stdout + push.stderr);
    assert.ok(push.stdout.includes(`${head} -> ${head}`), push.stdout);

    for (const eventName of ["schedule", "workflow_dispatch"]) {
      const run = check({
        GITHUB_ACTIONS: "true",
        GITHUB_EVENT_NAME: eventName,
        GITHUB_SHA: head,
      });
      assert.equal(run.status, 0, `${eventName}: ${run.stdout}${run.stderr}`);
      assert.ok(run.stdout.includes(`${head} -> ${head}`), run.stdout);
    }
  });
});

test("a PR uses the branch merge base and requires both event SHAs", () => {
  withGitFixture(({ root, git, commit, check }) => {
    const fork = git("rev-parse", "HEAD").trim();
    git("checkout", "--quiet", "-b", "topic");
    writeFileSync(join(root, "crates/demo/src/lib.rs"), DEBT + "fn added() -> Result<u8, String> { Ok(0) }\n");
    commit();
    const head = git("rev-parse", "HEAD").trim();
    git("checkout", "--quiet", "main");
    writeFileSync(join(root, "crates/demo/src/support.rs"), DEBT + "fn more() -> Result<u8, String> { Ok(0) }\n");
    commit();
    const base = git("rev-parse", "HEAD").trim();
    git("merge", "--quiet", "--no-ff", "--no-gpg-sign", "topic");
    const event = join(root, "event.json");
    const env = {
      GITHUB_ACTIONS: "true", GITHUB_EVENT_NAME: "pull_request",
      GITHUB_EVENT_PATH: event, GITHUB_SHA: git("rev-parse", "HEAD").trim(),
    };
    writeFileSync(event, JSON.stringify({ pull_request: { head: { sha: head }, base: { sha: base } } }));
    const result = check(env);
    assert.equal(result.status, 1, result.stdout + result.stderr);
    assert.ok(result.stdout.includes(`${fork} -> ${head}`), result.stdout);
    writeFileSync(event, JSON.stringify({ pull_request: { head: { sha: head } } }));
    const failed = check(env);
    assert.notEqual(failed.status, 0, failed.stdout);
    assert.match(failed.stderr, /PR base/);
  });
});

function repeatedLines(count, line = "const _: u8 = 0;") {
  return `${line}\n`.repeat(count);
}

test("per-file non-test LOC ratchet enforces 800-line cap on new files while ignoring test modules", () => {
  const base = withFixture({ "demo/src/lib.rs": "pub fn ok() {}\n" }, scanCrates);
  const okWithTests = withFixture(
    {
      "demo/src/lib.rs": "mod added;\npub fn ok() {}\n",
      "demo/src/added.rs":
        repeatedLines(800) +
        "#[cfg(test)]\nmod tests {\n" +
        repeatedLines(300, "    fn t() {}") +
        "}\n",
    },
    scanCrates,
  );
  assert.deepEqual(compare({ measured: okWithTests, base }).errors, []);

  const tooBig = withFixture(
    {
      "demo/src/lib.rs": "mod added;\npub fn ok() {}\n",
      "demo/src/added.rs": repeatedLines(801),
    },
    scanCrates,
  );
  const errors = compare({ measured: tooBig, base }).errors;
  assert.equal(errors.length, 1);
  assert.match(errors[0], /new production file has 801 non-test lines \(max 800 allowed\)/);
});

test("per-file non-test LOC ratchet caps existing files at 1500 and freezes mega-files > 1500", () => {
  const baseBelow = withFixture(
    { "demo/src/lib.rs": repeatedLines(1490) },
    scanCrates,
  );
  const atCap = withFixture(
    { "demo/src/lib.rs": repeatedLines(1500) },
    scanCrates,
  );
  assert.deepEqual(compare({ measured: atCap, base: baseBelow }).errors, []);

  const crossedCap = withFixture(
    { "demo/src/lib.rs": repeatedLines(1501) },
    scanCrates,
  );
  const crossedErrors = compare({ measured: crossedCap, base: baseBelow }).errors;
  assert.equal(crossedErrors.length, 1);
  assert.match(crossedErrors[0], /crossed 1500 non-test lines \(1490 -> 1501\)/);

  const baseMega = withFixture(
    { "demo/src/lib.rs": repeatedLines(1550) },
    scanCrates,
  );
  const megaSamePlusTests = withFixture(
    {
      "demo/src/lib.rs":
        repeatedLines(1550) +
        "#[cfg(test)]\nmod tests {\n" +
        repeatedLines(50, "    fn t() {}") +
        "}\n",
    },
    scanCrates,
  );
  assert.deepEqual(compare({ measured: megaSamePlusTests, base: baseMega }).errors, []);

  const megaGrew = withFixture(
    { "demo/src/lib.rs": repeatedLines(1551) },
    scanCrates,
  );
  const megaErrors = compare({ measured: megaGrew, base: baseMega }).errors;
  assert.equal(megaErrors.length, 1);
  assert.match(megaErrors[0], /mega-file grew from 1550 to 1551 non-test lines/);
});

test("maxFnLines prevents growing an existing long function and rejects new functions > 150 lines", () => {
  const baseLong = withFixture(
    { "demo/src/lib.rs": longFunction(75, "existing") },
    scanCrates,
  );
  const grewLong = withFixture(
    { "demo/src/lib.rs": longFunction(76, "existing") },
    scanCrates,
  );
  const grewErrors = compare({ measured: grewLong, base: baseLong }).errors;
  assert.equal(grewErrors.length, 1);
  assert.match(grewErrors[0], /max function length rose from 75 to 76 lines \(`existing`\)/);

  const shrunkLong = withFixture(
    { "demo/src/lib.rs": longFunction(74, "existing") },
    scanCrates,
  );
  assert.deepEqual(compare({ measured: shrunkLong, base: baseLong }).errors, []);

  // Existing 200-line function untouched passes, but adding a new 151-line function
  // in the same file fails even when longFunctions count and maxFnLines stay unchanged.
  const baseHuge = withFixture(
    {
      "demo/src/lib.rs": longFunction(200, "legacy_huge") + longFunction(75, "drop_me"),
    },
    scanCrates,
  );
  assert.deepEqual(compare({ measured: baseHuge, base: baseHuge }).errors, []);

  const addedOverCap = withFixture(
    {
      "demo/src/lib.rs":
        longFunction(200, "legacy_huge") +
        longFunction(151, "brand_new_huge") +
        `#[cfg(test)] ${longFunction(180, "test_huge")}`,
    },
    scanCrates,
  );
  const capErrors = compare({ measured: addedOverCap, base: baseHuge }).errors;
  assert.equal(capErrors.length, 1);
  assert.match(capErrors[0], /new function `brand_new_huge` has 151 lines \(max 150 allowed\)/);
});

test("full suppression lock counts all rustc, rustdoc, clippy and nested cfg_attr lint names", () => {
  const source = `
    #![allow(missing_docs)]
    #[allow(dead_code, unused_variables, reason = "legacy")]
    #[expect(deprecated, clippy::too_many_lines, rustdoc::bare_urls)]
    #[cfg_attr(not(test), allow(unused_imports))]
    #[cfg_attr(feature = "extra", cfg_attr(not(test), expect(unused_mut, dead_code)))]
    #[cfg_attr(test, allow(dead_code, unused_variables))]
    fn live() {}
    #[cfg(test)]
    #[allow(dead_code)]
    fn test_only() {}
  `;
  assert.deepEqual(
    scanSource(source).counts,
    counts({ lintSuppressions: 9 }),
  );
});

test("stray globals ratchet counts thread_local!, OnceLock, and LazyLock outside worker_caches.rs", () => {
  const source = `
    use std::sync::{LazyLock, OnceLock};
    // thread_local! OnceLock LazyLock
    const S: &str = "thread_local! OnceLock LazyLock";
    thread_local! { static LOCAL: u8 = 0; }
    static A: OnceLock<u8> = OnceLock::new();
    static B: LazyLock<u8> = LazyLock::new(|| 1);
    #[cfg(test)]
    mod tests {
      use std::sync::{LazyLock, OnceLock};
      thread_local! { static T: u8 = 0; }
      static X: OnceLock<u8> = OnceLock::new();
      static Y: LazyLock<u8> = LazyLock::new(|| 1);
    }
  `;
  // 1 thread_local! + 3 OnceLock (use, type, ::new) + 3 LazyLock (use, type, ::new) = 7
  assert.deepEqual(scanSource(source).counts, counts({ strayGlobals: 7 }));

  const base = withFixture(
    {
      "demo/src/lib.rs": "mod worker_caches;\npub fn ok() {}\n",
      "demo/src/worker_caches.rs": "thread_local! { static CACHE: u8 = 0; }\n",
    },
    scanCrates,
  );
  assert.deepEqual(base, {});

  const addedInWorkerCaches = withFixture(
    {
      "demo/src/lib.rs": "mod worker_caches;\npub fn ok() {}\n",
      "demo/src/worker_caches.rs":
        "use std::sync::OnceLock;\nthread_local! { static CACHE: u8 = 0; }\nstatic X: OnceLock<u8> = OnceLock::new();\n",
    },
    scanCrates,
  );
  assert.deepEqual(compare({ measured: addedInWorkerCaches, base }).errors, []);

  const addedOutside = withFixture(
    {
      "demo/src/lib.rs": "mod worker_caches;\nthread_local! { static STRAY: u8 = 0; }\n",
      "demo/src/worker_caches.rs": "thread_local! { static CACHE: u8 = 0; }\n",
    },
    scanCrates,
  );
  const errors = compare({ measured: addedOutside, base }).errors;
  assert.equal(errors.length, 1);
  assert.match(errors[0], /thread_local!\/OnceLock\/LazyLock outside worker_caches\.rs rose from 0 to 1/);
});
