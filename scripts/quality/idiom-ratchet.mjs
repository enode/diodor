import { execFileSync } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { execWithInput } from "./process-input.mjs";
import {
  addStructuralCounts,
  compareStructuralFiles,
  structuralBaseline,
  structuralDiagnostics,
} from "./idiom-structure.mjs";

// Counts non-idiomatic patterns in production Rust under crates/*/src and
// holds each workspace total to its count at the merge-base with main.

const CRATES_DIR = "crates";

const PATTERNS = {
  stringErrors: "Result<…, String>",
  numericCasts: "numeric `as` casts",
  lintSuppressions: "#[allow/expect(…)] lint names",
  floatEpochMs: "`<name>_ms: f64`",
  nanSentinels: "f64::NAN and .is_nan()",
  expects: ".expect(",
  unwraps: ".unwrap(",
  panics: "panic!",
  untypedJson: "serde_json::Value",
  strayGlobals: "thread_local!/OnceLock/LazyLock outside worker_caches.rs",
  longFunctions: "long-functions",
  bareLoops: "bare-loops",
};
const CAST_TYPES = new Set([
  "u8",
  "u16",
  "u32",
  "u64",
  "u128",
  "usize",
  "i8",
  "i16",
  "i32",
  "i64",
  "i128",
  "isize",
  "f32",
  "f64",
]);
const TEST_FILE =
  /(?:^|\/)tests\/|tests\.rs$|proptests[^/]*\.rs$|(?:^|\/)kani_proofs\.rs$/;
const TOKEN = /\s+|[A-Za-z_]\w*|\d(?:\w|\.(?=\d))*|::|->|=>|[\s\S]/gy;

function skipQuoted(source, start) {
  let j = start + 1;
  while (j < source.length && source[j] !== '"') {
    j += source[j] === "\\" ? 2 : 1;
  }
  return j + 1;
}

function closingIndex(source, found) {
  return found === -1 ? source.length : found;
}

// Each lexer returns the index after what it consumed at `i`, or undefined
// when the source at `i` is not its kind of token.
function lexComment(source, i) {
  if (source.startsWith("//", i)) {
    return closingIndex(source, source.indexOf("\n", i));
  }
  if (!source.startsWith("/*", i)) {
    return undefined;
  }
  let depth = 0;
  let j = i;
  do {
    if (source.startsWith("/*", j)) {
      depth++;
      j += 2;
    } else if (source.startsWith("*/", j)) {
      depth--;
      j += 2;
    } else {
      j++;
    }
  } while (j < source.length && depth > 0);
  return j;
}

function lexString(source, i, tokens) {
  if (source[i] !== '"') {
    return undefined;
  }
  const end = skipQuoted(source, i);
  tokens.push(source.slice(i, end - 1));
  return end;
}

/** Reads a character literal as one `'` token, or skips a lifetime. */
function lexQuote(source, i, tokens) {
  if (source[i] !== "'") {
    return undefined;
  }
  if (source[i + 1] === "\\") {
    tokens.push("'");
    return closingIndex(source, source.indexOf("'", i + 3)) + 1;
  }
  const width = source.codePointAt(i + 1) > 0xffff ? 2 : 1;
  if (source[i + 1 + width] === "'") {
    tokens.push("'");
    return i + 2 + width;
  }
  return i + 1 + /^\w*/.exec(source.slice(i + 1, i + 129))[0].length;
}

/** Reads an identifier, or a raw, byte or C string, or a byte literal. */
function lexWord(source, i, word, tokens) {
  const raw =
    word === "r" || word === "br" || word === "cr"
      ? /^(?:br|cr|r)(#*)"/.exec(source.slice(i, i + 64))
      : null;
  if (raw) {
    const close = `"${raw[1]}`;
    const start = i + raw[0].length;
    const end = closingIndex(source, source.indexOf(close, start));
    tokens.push(`"${source.slice(start, end)}`);
    return end + close.length;
  }
  const prefixed = word === "b" || word === "c";
  if (prefixed && source[i + 1] === '"') {
    return lexString(source, i + 1, tokens);
  }
  if (word === "b" && source[i + 1] === "'") {
    return lexQuote(source, i + 1, tokens);
  }
  tokens.push(word);
  return i + word.length;
}

/**
 * Splits Rust source into identifier, number, punctuation and string tokens. A
 * string token keeps its opening quote, so it never equals an identifier, and a
 * character literal is one `'` token. Comments and lifetimes are dropped.
 */
function tokenize(source) {
  const tokens = [];
  const offsets = [];
  const comments = [];
  TOKEN.lastIndex = 0;
  let match;
  while ((match = TOKEN.exec(source)) !== null) {
    const token = match[0];
    const i = match.index;
    const code = token.charCodeAt(0);
    const previousLength = tokens.length;
    let end;
    if (
      code === 32 ||
      (code >= 9 && code <= 13) ||
      (code > 127 && /\s/.test(source[i]))
    ) {
      continue;
    } else if (code === 47) {
      end = lexComment(source, i);
      if (end === undefined) {
        tokens.push(token);
      } else if (source.startsWith("//", i)) {
        comments.push({ offset: i, text: source.slice(i, end) });
      }
    } else if (code === 34) {
      end = lexString(source, i, tokens);
    } else if (code === 39) {
      end = lexQuote(source, i, tokens);
    } else if (
      (code >= 65 && code <= 90) ||
      code === 95 ||
      (code >= 97 && code <= 122)
    ) {
      end = lexWord(source, i, token, tokens);
    } else {
      tokens.push(token);
    }
    if (end !== undefined) {
      TOKEN.lastIndex = end;
    }
    if (tokens.length > previousLength) {
      offsets.push(i);
    }
  }
  return { tokens, offsets, comments };
}

const OPEN = new Set(["(", "[", "{"]);
const CLOSE = new Set([")", "]", "}"]);

/** Returns the index of the token closing the group that opens at `start`. */
function groupEnd(tokens, start) {
  let depth = 0;
  for (let i = start; i < tokens.length; i++) {
    if (OPEN.has(tokens[i])) {
      depth++;
    } else if (CLOSE.has(tokens[i])) {
      depth--;
      if (depth === 0) {
        return i;
      }
    }
  }
  return tokens.length - 1;
}

/** Splits the tokens of a parenthesised list into its top-level items. */
function listItems(tokens) {
  const items = [[]];
  let depth = 0;
  for (const token of tokens) {
    if (OPEN.has(token)) {
      depth++;
    } else if (CLOSE.has(token)) {
      depth--;
    }
    if (token === "," && depth === 0) {
      items.push([]);
    } else {
      items.at(-1).push(token);
    }
  }
  return items.filter((item) => item.length > 0);
}

/** Whether a `cfg` predicate holds only in test or proof builds. */
function testOnlyPredicate(tokens) {
  if (tokens.length === 1) {
    return tokens[0] === "test" || tokens[0] === "kani";
  }
  const [name, open] = tokens;
  if (open !== "(" || (name !== "all" && name !== "any")) {
    return false;
  }
  const args = listItems(tokens.slice(2, -1));
  return name === "all"
    ? args.some(testOnlyPredicate)
    : args.length > 0 && args.every(testOnlyPredicate);
}

function testOnlyAttribute(content) {
  return (
    (content.length === 1 && content[0] === "test") ||
    (content[0] === "cfg" &&
      content[1] === "(" &&
      testOnlyPredicate(content.slice(2, -1)))
  );
}

function countSuppressions(content) {
  let count = 0;
  for (let i = 0; i < content.length; i++) {
    if (content[i] === "cfg_attr" && content[i + 1] === "(") {
      const end = groupEnd(content, i + 1);
      const [predicate, ...attrs] = listItems(content.slice(i + 2, end));
      if (predicate && !testOnlyPredicate(predicate)) {
        count += attrs.reduce((sum, attr) => sum + countSuppressions(attr), 0);
      }
      i = end;
    } else if (
      (content[i] === "allow" || content[i] === "expect") &&
      content[i + 1] === "("
    ) {
      const end = groupEnd(content, i + 1);
      for (const item of listItems(content.slice(i + 2, end))) {
        if (item[1] !== "=") {
          count++;
        }
      }
      i = end;
    }
  }
  return count;
}

/** Whether the generic list opening at `start` (`<`) ends in a bare `String` argument. */
function genericEndsInString(tokens, start) {
  let depth = 0;
  let lastComma = -1;
  for (let i = start; i < tokens.length; i++) {
    const token = tokens[i];
    if (OPEN.has(token)) {
      i = groupEnd(tokens, i);
    } else if (token === "<") {
      depth++;
    } else if (token === ">") {
      depth--;
      if (depth === 0) {
        return (
          token === ">" &&
          lastComma !== -1 &&
          i - (tokens[i - 1] === "," ? 1 : 0) === lastComma + 2 &&
          tokens[lastComma + 1] === "String"
        );
      }
    } else if (token === "," && depth === 1 && tokens[i + 1] !== ">") {
      lastComma = i;
    } else if (token === ";" && depth === 1) {
      return false;
    }
  }
  return false;
}

/** @internal Exported for testing */
export function emptyCounts() {
  return Object.fromEntries(Object.keys(PATTERNS).map((key) => [key, 0]));
}

const NO_PENDING = {
  testOnly: false,
  path: undefined,
  suppressions: 0,
  firstAttrOffset: undefined,
};
// Tokens between an attribute and the `mod` it applies to.
const VISIBILITY = new Set(["pub", "(", "crate", "super", ")"]);

function attributeOpen(tokens, i) {
  if (tokens[i] !== "#") {
    return undefined;
  }
  if (tokens[i + 1] === "[") {
    return i + 1;
  }
  return tokens[i + 1] === "!" && tokens[i + 2] === "[" ? i + 2 : undefined;
}

function currentScope(state) {
  return state.inline[state.inline.length - 1] ?? state;
}

/** Reads the attribute opening at `open`; returns its closing index. */
function onAttribute(tokens, i, open, state) {
  const close = groupEnd(tokens, open);
  const content = tokens.slice(open + 1, close);
  const inner = open === i + 2;
  if (inner) {
    currentScope(state).counts.lintSuppressions += countSuppressions(content);
  } else {
    state.pending = {
      ...state.pending,
      firstAttrOffset: state.pending.firstAttrOffset ?? state.sourceOffsets[i],
      suppressions: state.pending.suppressions + countSuppressions(content),
    };
  }
  if (testOnlyAttribute(content)) {
    if (!inner) {
      state.pending = { ...state.pending, testOnly: true };
    } else if (state.depth === 0) {
      state.testFile = true;
    } else if (state.inline.at(-1)?.depth === state.depth) {
      currentScope(state).testOnly = true;
    }
  }
  if (content[0] === "path" && content[1] === "=") {
    state.pending = { ...state.pending, path: content[2]?.slice(1) };
  }
  return close;
}

/** Skips the item a test-only attribute applies to; returns its last index. */
function onTestItem(tokens, i, state) {
  const end = itemEnd(tokens, i);
  const mod = modDeclaration(tokens, i, end);
  if (mod && !mod.external) {
    onToken(tokens, mod.index, state);
    return mod.index + 1;
  }
  if (mod?.external) {
    state.modules.push({
      name: mod.name,
      path: state.pending.path,
      inline: [...state.inline],
      testOnly: true,
    });
  }
  const startOffset = state.pending.firstAttrOffset ?? state.sourceOffsets[i];
  const endOffset = state.sourceOffsets[end];
  if (startOffset !== undefined && endOffset !== undefined) {
    state.testRanges.push([startOffset, endOffset]);
  }
  state.pending = NO_PENDING;
  return end;
}

/**
 * Closes a brace, folding an inline module's production counts and token
 * positions into its parent. Returns whether it closed a test-only module, whose
 * closing brace belongs to it rather than to production code.
 */
function closeBrace(state, endOffset) {
  let closesTestModule = false;
  if (state.inline.at(-1)?.depth === state.depth) {
    const scope = state.inline.pop();
    closesTestModule = scope.testOnly;
    if (!scope.testOnly) {
      const parent = currentScope(state);
      for (const [pattern, count] of Object.entries(scope.counts)) {
        parent.counts[pattern] += count;
      }
      for (const offset of scope.offsets) {
        parent.offsets.push(offset);
      }
    } else if (scope.startOffset !== undefined && endOffset !== undefined) {
      state.testRanges.push([scope.startOffset, endOffset]);
    }
  }
  state.depth--;
  return closesTestModule;
}

function onToken(tokens, i, state) {
  const token = tokens[i];
  // `pub(self)` and `pub(in path)` keep pending attributes for the item.
  if (
    token === "pub" &&
    tokens[i + 1] === "(" &&
    state.pending !== NO_PENDING
  ) {
    return groupEnd(tokens, i + 1);
  }
  if (token === "mod" && /^\w+$/.test(tokens[i + 1] ?? "")) {
    if (tokens[i + 2] === ";") {
      state.modules.push({
        name: tokens[i + 1],
        path: state.pending.path,
        inline: [...state.inline],
        testOnly: Boolean(
          currentScope(state).testOnly || state.pending.testOnly,
        ),
      });
    } else if (tokens[i + 2] === "{") {
      state.inline.push({
        name: tokens[i + 1],
        path: state.pending.path,
        depth: state.depth + 1,
        testOnly: Boolean(
          currentScope(state).testOnly || state.pending.testOnly,
        ),
        startOffset: state.pending.firstAttrOffset ?? state.sourceOffsets[i],
        counts: emptyCounts(),
        offsets: [],
        sourceOffsets: state.sourceOffsets,
      });
    }
  }
  if (state.pending !== NO_PENDING && !VISIBILITY.has(token)) {
    currentScope(state).counts.lintSuppressions += state.pending.suppressions;
    state.pending = NO_PENDING;
  }
  let closesTestModule = false;
  if (token === "{") {
    state.depth++;
  } else if (token === "}") {
    closesTestModule = closeBrace(state, state.sourceOffsets[i]);
  }
  if (!closesTestModule && !currentScope(state).testOnly) {
    visitProduction(tokens, i, currentScope(state));
  }
  return i;
}

function visitProduction(tokens, i, scope) {
  countAt(tokens, i, scope.counts);
  scope.offsets.push(scope.sourceOffsets[i]);
}

/**
 * Counts the patterns in one file, skipping items under a test-only `cfg`.
 * Returns the counts, production token positions and the external modules
 * the file declares, each marked `testOnly` when its declaration is.
 *
 * @internal Exported for testing
 */
export function scanSource(source) {
  const { tokens, offsets, comments } = tokenize(source);
  const state = {
    counts: emptyCounts(),
    offsets: [],
    sourceOffsets: offsets,
    testRanges: [],
    modules: [],
    // Inline `mod name {` blocks enclosing the current token.
    inline: [],
    depth: 0,
    testFile: false,
    pending: NO_PENDING,
  };
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    if (
      state.pending === NO_PENDING &&
      token !== "#" &&
      token !== "mod" &&
      token !== "{" &&
      token !== "}"
    ) {
      const scope = currentScope(state);
      if (!scope.testOnly) {
        visitProduction(tokens, i, scope);
      }
      continue;
    }
    const open = attributeOpen(tokens, i);
    if (open !== undefined) {
      i = onAttribute(tokens, i, open, state);
    } else if (state.pending.testOnly) {
      i = onTestItem(tokens, i, state);
    } else {
      i = onToken(tokens, i, state);
    }
  }
  const counts = state.testFile ? emptyCounts() : state.counts;
  return {
    counts,
    offsets: state.testFile ? [] : state.offsets,
    testRanges: state.testFile ? [] : state.testRanges,
    comments,
    modules: state.modules,
    testFile: state.testFile,
  };
}

function millisecondBinding(token) {
  return token.endsWith("_ms") && /^[A-Za-z_]\w*$/.test(token);
}

/** Whether `<name>_ms: f64` at `i` annotates a type rather than a field value. */
function floatMillisecondBinding(tokens, i) {
  return (
    millisecondBinding(tokens[i]) &&
    tokens[i + 1] === ":" &&
    tokens[i + 2] === "f64" &&
    // `f64::from(..)` or `f64::MAX` is a field value, not a type annotation.
    tokens[i + 3] !== "::"
  );
}

const DOT_CALLS = {
  __proto__: null,
  expect: "expects",
  is_nan: "nanSentinels",
  unwrap: "unwraps",
};

function countAt(tokens, i, counts) {
  const token = tokens[i];
  const next = tokens[i + 1];
  // `Result::<..>` (turbofish) opens its generic list one token later.
  const resultOpen = next === "::" ? i + 2 : i + 1;
  if (
    token === "Result" &&
    tokens[resultOpen] === "<" &&
    genericEndsInString(tokens, resultOpen)
  ) {
    counts.stringErrors++;
  } else if (token === "as" && CAST_TYPES.has(next)) {
    counts.numericCasts++;
  } else if (floatMillisecondBinding(tokens, i)) {
    counts.floatEpochMs++;
  } else if (token === "f64" && next === "::" && tokens[i + 2] === "NAN") {
    counts.nanSentinels++;
  } else if (token === "." && tokens[i + 2] === "(" && DOT_CALLS[next]) {
    counts[DOT_CALLS[next]]++;
  } else if (token === "panic" && next === "!") {
    counts.panics++;
  } else if (
    token === "serde_json" &&
    next === "::" &&
    tokens[i + 2] === "Value"
  ) {
    counts.untypedJson++;
  } else if (
    (token === "thread_local" && next === "!") ||
    token === "OnceLock" ||
    token === "LazyLock"
  ) {
    counts.strayGlobals++;
  }
}

const ITEM_KEYWORDS = new Set([
  "const",
  "enum",
  "extern",
  "fn",
  "impl",
  "macro_rules",
  "mod",
  "static",
  "struct",
  "trait",
  "type",
  "unsafe",
  "use",
]);

const EXPRESSION_CONTINUATIONS = new Set([
  "else",
  ".",
  "?",
  "as",
  "(",
  "[",
  "+",
  "-",
  "*",
  "/",
  "%",
  "&",
  "|",
  "^",
  "<",
  ">",
  "=",
  "!",
  "::",
]);

function endsAtBlock(token, shape, next) {
  return (
    token === "{" && !(shape.endsAtComma && EXPRESSION_CONTINUATIONS.has(next))
  );
}

/** Returns the index of the item's keyword or name, past its modifiers. */
function itemFirst(tokens, start) {
  let first = start;
  if (tokens[first] === "pub") {
    first =
      tokens[first + 1] === "(" ? groupEnd(tokens, first + 1) + 1 : first + 1;
  }
  while (
    tokens[first] === "async" ||
    tokens[first] === "unsafe" ||
    tokens[first] === "default"
  ) {
    first++;
  }
  return first;
}

/** Returns the index of the unmatched bracket enclosing `start`, or -1. */
function enclosingOpen(tokens, start) {
  let depth = 0;
  for (let i = start - 1; i >= 0; i--) {
    if (CLOSE.has(tokens[i])) {
      depth++;
    } else if (OPEN.has(tokens[i])) {
      if (depth === 0) {
        return i;
      }
      depth--;
    }
  }
  return -1;
}

const HEADER_KEYWORDS = new Set(["enum", "fn", "struct", "union"]);

/**
 * Returns the `enum`, `fn`, `struct` or `union` keyword of the header before
 * the bracket at `open`, searching back to the previous statement or the
 * enclosing bracket.
 */
function headerKeyword(tokens, open) {
  let depth = 0;
  for (let i = open - 1; i >= 0; i--) {
    const token = tokens[i];
    if (token === ")" || token === "]") {
      depth++;
    } else if (token === "(" || token === "[") {
      if (depth === 0) {
        return undefined;
      }
      depth--;
    } else if (depth > 0) {
      continue;
    } else if (token === ";" || token === "{" || token === "}") {
      return undefined;
    } else if (HEADER_KEYWORDS.has(token)) {
      return token;
    }
  }
  return undefined;
}

/**
 * Whether `start` is inside a struct, union or enum variant's fields or a
 * function's parameters, where every `<` opens generics. A struct literal's
 * fields hold expressions instead.
 */
function inDeclaration(tokens, start) {
  const open = enclosingOpen(tokens, start);
  if (open === -1) {
    return false;
  }
  const keyword = headerKeyword(tokens, open);
  if (keyword === "struct" || keyword === "union") {
    return true;
  }
  if (keyword === "fn") {
    return tokens[open] === "(";
  }
  const body = enclosingOpen(tokens, open);
  return (
    tokens[open] !== "[" &&
    body !== -1 &&
    tokens[body] === "{" &&
    headerKeyword(tokens, body) === "enum"
  );
}

/**
 * Returns how a `<` before the item's `=` is read: in an item header, a `let`
 * pattern, a field declaration or a parameter it opens generics; elsewhere
 * (conditions, struct-literal values) it is a comparison.
 */
function genericContext(tokens, start) {
  const keyword = tokens[itemFirst(tokens, start)];
  return ITEM_KEYWORDS.has(keyword) ||
    keyword === "let" ||
    inDeclaration(tokens, start)
    ? "header"
    : "expression";
}

/** Whether the `<` at `i` follows the type of an `as` cast, where it is never a comparison. */
function followsCastType(tokens, i) {
  let type = i - 1;
  while (tokens[type - 1] === "::") {
    type -= 2;
  }
  return tokens[type - 1] === "as";
}

/** Whether the `<` at `open` starts a qualified path: its `>` precedes `::`. */
function opensQualifiedPath(tokens, open) {
  let depth = 0;
  for (let i = open; i < tokens.length; i++) {
    const token = tokens[i];
    if (OPEN.has(token)) {
      i = groupEnd(tokens, i);
    } else if (token === "<") {
      depth++;
    } else if (token === ">" && --depth === 0) {
      return tokens[i + 1] === "::";
    } else if (token === ";" || token === "=>" || CLOSE.has(token)) {
      return false;
    }
  }
  return false;
}

/** Returns the generic depth after the `<` or `>` at `i`. */
function nextGenericDepth(tokens, i, context, depth) {
  if (tokens[i] === ">") {
    return Math.max(0, depth - 1);
  }
  const opens =
    context === "header" ||
    depth > 0 ||
    tokens[i - 1] === "::" ||
    followsCastType(tokens, i) ||
    opensQualifiedPath(tokens, i);
  return opens ? depth + 1 : depth;
}

/**
 * Returns whether the item starting at `start` can end at a top-level comma,
 * and whether a top-level block ends it before and after its `=`.
 */
function itemShape(tokens, start) {
  const keyword = tokens[itemFirst(tokens, start)];
  // A `let`, `const` or `static` initializer can be a block followed by more
  // of the expression (`{ .. }.expect(..)`), so it ends only at `;`.
  if (keyword === "let") {
    return { endsAtComma: false, blockEndsItem: false, blockEndsValue: false };
  }
  return {
    endsAtComma: !ITEM_KEYWORDS.has(keyword),
    blockEndsItem: true,
    blockEndsValue: keyword !== "const" && keyword !== "static",
  };
}

// Tokens a closure's parameter list can follow, where `|` is not a bit-or.
const CLOSURE_LEADS = new Set(["=>", "=", ":", "move", "return"]);

/** Returns the `|` closing the closure parameters at `open`, or `open` for a bit-or. */
function closureParamsEnd(tokens, open) {
  if (!CLOSURE_LEADS.has(tokens[open - 1])) {
    return open;
  }
  for (let i = open + 1; i < tokens.length; i++) {
    const token = tokens[i];
    if (token === "|") {
      return i;
    }
    if (OPEN.has(token)) {
      i = groupEnd(tokens, i);
    } else if (
      token === ";" ||
      token === "=" ||
      token === "=>" ||
      CLOSE.has(token)
    ) {
      return open;
    }
  }
  return open;
}

/** Returns the `=>` of the match arm starting at `start`, or -1 for anything else. */
function armArrow(tokens, start) {
  for (let i = start; i < tokens.length; i++) {
    const token = tokens[i];
    if (token === "=>") {
      return i;
    }
    if (OPEN.has(token)) {
      i = groupEnd(tokens, i);
    } else if (token === ";" || CLOSE.has(token)) {
      return -1;
    }
  }
  return -1;
}

const BLOCK_KEYWORDS = new Set(["if", "match", "loop", "while", "for"]);

function startsBlockExpression(tokens, i) {
  return (
    tokens[i] === "{" ||
    BLOCK_KEYWORDS.has(tokens[i]) ||
    ((tokens[i] === "unsafe" || tokens[i] === "const") && tokens[i + 1] === "{")
  );
}

// Tokens after which an expression operand starts, so a `{` there opens a
// block operand rather than a control-flow body.
const OPERAND_LEADS = new Set([
  "if",
  "while",
  "match",
  "in",
  "=",
  "!",
  "&",
  "|",
  "^",
  "+",
  "-",
  "*",
  "/",
  "%",
  // A loop label before a nested `loop`, `while` or `for`.
  ":",
]);

/**
 * Returns the closing brace of the block expression starting at `start`, or
 * undefined when `start` holds something else. A pattern's braces (`if let`,
 * `while let`, `for`), a braced const argument and a block-valued condition,
 * scrutinee or iterator (`while { .. } { .. }`) do not end it.
 */
function blockExpressionEnd(tokens, start) {
  // A loop label's lifetime is not a token, so the label leaves only its `:`.
  const first = tokens[start] === ":" ? start + 1 : start;
  if (!startsBlockExpression(tokens, first)) {
    return undefined;
  }
  let inPattern = tokens[first] === "for";
  let operand = false;
  let genericDepth = 0;
  for (let i = first; i < tokens.length; i++) {
    const token = tokens[i];
    if (
      i > first &&
      operand &&
      !inPattern &&
      startsBlockExpression(tokens, i)
    ) {
      i = blockExpressionEnd(tokens, i);
      operand = false;
    } else if (OPEN.has(token)) {
      i = groupEnd(tokens, i);
      if (
        token === "{" &&
        !inPattern &&
        genericDepth === 0 &&
        tokens[i + 1] !== "else"
      ) {
        return i;
      }
      operand = false;
    } else if (CLOSE.has(token)) {
      return i - 1;
    } else if (token === "<" || token === ">") {
      const depth = genericDepth;
      genericDepth = nextGenericDepth(tokens, i, "expression", depth);
      // A comparison leaves the depth unchanged.
      operand = token === "<" ? genericDepth === depth : depth === 0;
    } else {
      if (token === "let") {
        inPattern = true;
      } else if (token === "=" || token === "in") {
        inPattern = false;
      }
      operand = OPERAND_LEADS.has(token);
    }
  }
  return tokens.length - 1;
}

const COMMA_ENDED = {
  endsAtComma: true,
  blockEndsItem: false,
  blockEndsValue: false,
};

/** Returns the index of the token ending the scan from `start`. */
function scanToEnd(tokens, start, shape, startContext) {
  let context = startContext;
  let blockEnds = shape.blockEndsItem;
  let genericDepth = 0;
  for (let i = start; i < tokens.length; i++) {
    const token = tokens[i];
    if (token === "#" && tokens[i + 1] === "[") {
      i = groupEnd(tokens, i + 1);
    } else if (OPEN.has(token)) {
      i = groupEnd(tokens, i);
      if (
        genericDepth === 0 &&
        blockEnds &&
        endsAtBlock(token, shape, tokens[i + 1])
      ) {
        return i;
      }
    } else if (CLOSE.has(token)) {
      return i - 1;
    } else if (token === "=" && genericDepth === 0) {
      context = "expression";
      blockEnds = shape.blockEndsValue;
    } else if (token === "<" || token === ">") {
      genericDepth = nextGenericDepth(tokens, i, context, genericDepth);
    } else if (token === "|") {
      i = closureParamsEnd(tokens, i);
    } else if (
      token === ";" ||
      (token === "," && shape.endsAtComma && genericDepth === 0)
    ) {
      return i;
    }
  }
  return tokens.length - 1;
}

/** Returns the closing brace of a macro invocation leading a statement. */
function braceMacroStatementEnd(tokens, start) {
  const open = enclosingOpen(tokens, start);
  if ((open !== -1 && tokens[open] !== "{") || inDeclaration(tokens, start)) {
    return undefined;
  }
  let i = tokens[start] === "::" ? start + 1 : start;
  while (/^[A-Za-z_]\w*$/.test(tokens[i] ?? "")) {
    if (tokens[i] === "r" && tokens[i + 1] === "#") {
      i += 2;
    }
    if (tokens[i + 1] === "!" && tokens[i + 2] === "{") {
      return groupEnd(tokens, i + 2);
    }
    if (tokens[i + 1] !== "::") {
      break;
    }
    i += 2;
  }
  return undefined;
}

/**
 * Returns the last token index of the item, statement, field or match arm
 * starting at `start`. As in rustc, a block expression leading a statement or
 * an arm's value ends at its closing brace unless `.` or `?` continues it; only
 * then, or for any other value, does the arm need its comma.
 */
function itemEnd(tokens, start) {
  const arrow = armArrow(tokens, start);
  const valueStart = arrow === -1 ? start : arrow + 1;
  const blockEnd =
    blockExpressionEnd(tokens, valueStart) ??
    (arrow === -1 ? braceMacroStatementEnd(tokens, start) : undefined);
  if (blockEnd !== undefined) {
    const next = tokens[blockEnd + 1];
    return next === "." || next === "?"
      ? scanToEnd(tokens, blockEnd + 1, COMMA_ENDED, "expression")
      : blockEnd;
  }
  return arrow === -1
    ? scanToEnd(
        tokens,
        start,
        itemShape(tokens, start),
        genericContext(tokens, start),
      )
    : scanToEnd(tokens, valueStart, COMMA_ENDED, "expression");
}

function modDeclaration(tokens, start, end) {
  for (let i = start; i <= end; i++) {
    if (tokens[i] === "mod" && /^\w+$/.test(tokens[i + 1] ?? "")) {
      return { name: tokens[i + 1], external: tokens[i + 2] === ";", index: i };
    }
    if (tokens[i] === "{" || tokens[i] === ";") {
      return undefined;
    }
  }
  return undefined;
}

function listRustFiles(dir) {
  return readdirSync(dir, { withFileTypes: true, recursive: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith(".rs"))
    .map((entry) => join(entry.parentPath, entry.name));
}

function moduleDir(file) {
  const name = file.slice(file.lastIndexOf(sep) + 1);
  return name === "lib.rs" || name === "main.rs" || name === "mod.rs"
    ? dirname(file)
    : file.slice(0, -3);
}

/** Resolves the file an external `mod` declaration in `file` loads. */
function resolveModule(file, mod, viaPath, exists) {
  // As in rustc, `#[path]` resolves against the directory of the file or of
  // an enclosing inline `#[path]`, while unattributed children also descend
  // into a non-mod.rs file's stem. A file loaded through `#[path]` resolves
  // its own children like a mod.rs.
  let pathDir = dirname(file);
  let base = viaPath ? pathDir : moduleDir(file);
  for (const entry of mod.inline) {
    pathDir =
      entry.path === undefined
        ? join(base, entry.name)
        : join(pathDir, entry.path);
    base = pathDir;
  }
  if (mod.path !== undefined) {
    return join(pathDir, mod.path);
  }
  const flat = join(base, `${mod.name}.rs`);
  return exists(flat) ? flat : join(base, mod.name, "mod.rs");
}

/**
 * Returns the source files compiled only for tests across the workspace.
 * Module declarations are followed across crates, so a file that any
 * production `mod` declaration reaches, including a `#[path]` from another
 * crate, stays production. Files reached only through test-only `mod`
 * declarations, and files named like tests, are test-only; a file no
 * declaration in its own crate reaches counts as production.
 */
function testOnlyFiles(crates) {
  const scans = new Map();
  const crateOf = new Map();
  for (const [crateDir, crateScans] of crates) {
    for (const [file, scan] of crateScans) {
      scans.set(file, scan);
      crateOf.set(file, crateDir);
    }
  }
  const files = [...scans.keys()];
  const exists = (path) => scans.has(path);
  const graph = new Map();
  const reachedInCrate = new Set();
  const pending = files.map((file) => ({ file, viaPath: false }));
  for (let i = 0; i < pending.length; i++) {
    const { file, viaPath } = pending[i];
    const key = `${file}:${viaPath}`;
    if (graph.has(key) || !scans.has(file)) {
      continue;
    }
    const children = scans.get(file).modules.map((mod) => ({
      file: resolveModule(file, mod, viaPath, exists),
      viaPath: mod.path !== undefined,
      testOnly: mod.testOnly,
    }));
    graph.set(key, children);
    for (const child of children) {
      if (crateOf.get(child.file) === crateOf.get(file)) {
        reachedInCrate.add(child.file);
      }
      pending.push(child);
    }
  }
  const srcPath = (file) =>
    relative(join(crateOf.get(file), "src"), file)
      .split(sep)
      .join("/");
  // Cargo builds these as the crate's library and binaries whatever else
  // includes them, so a test-only `#[path]` import cannot make them test code.
  const cargoRoot = (file) =>
    /^(?:lib|main)\.rs$|^bin\/[^/]+\.rs$|^bin\/[^/]+\/main\.rs$/.test(
      srcPath(file),
    );
  // A file name is only a hint for files no module declaration reaches; a
  // reached file is test code only through `#![cfg(test)]` or a test-only edge.
  const namedTest = (file) =>
    TEST_FILE.test(srcPath(file)) || scans.get(file).testFile;
  const productionFiles = new Set();
  const testFiles = new Set();
  const visited = new Set();
  const mark = (file, viaPath, testOnly) => {
    if (!scans.has(file)) {
      return;
    }
    testOnly ||= scans.get(file).testFile;
    const key = `${file}:${viaPath}:${testOnly}`;
    if (visited.has(key)) {
      return;
    }
    visited.add(key);
    (testOnly ? testFiles : productionFiles).add(file);
    for (const child of graph.get(`${file}:${viaPath}`) ?? []) {
      mark(child.file, child.viaPath, testOnly || child.testOnly);
    }
  };
  for (const file of files) {
    if (cargoRoot(file)) {
      mark(file, false, false);
    } else if (!reachedInCrate.has(file)) {
      mark(file, false, namedTest(file));
    }
  }
  return new Set([...testFiles].filter((file) => !productionFiles.has(file)));
}

/**
 * Counts production code in one crate's `src`, skipping `testOnly` files.
 */
function scanCrate(crateDir, scans, testOnly) {
  const crate = crateDir.slice(crateDir.lastIndexOf(sep) + 1);
  const total = emptyCounts();
  for (const file of [...scans.keys()].toSorted()) {
    if (testOnly.has(file)) {
      continue;
    }
    for (const [pattern, count] of Object.entries(scans.get(file).counts)) {
      total[pattern] += count;
    }
  }
  return [crate, total];
}

/**
 * Counts every crate under `cratesDir`, dropping keys whose counts are all zero.
 *
 * @internal Exported for testing
 */
export function scanCrates(cratesDir) {
  return scanWorkspace(readCrates(cratesDir));
}

function readCrates(cratesDir) {
  const crates = readdirSync(cratesDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .toSorted();
  return new Map(
    crates.map((crate) => {
      const crateDir = join(cratesDir, crate);
      const scans = new Map(
        listRustFiles(join(crateDir, "src")).map((file) => [
          file,
          scanFile(readFileSync(file, "utf8")),
        ]),
      );
      return [crateDir, scans];
    }),
  );
}

function scanWorkspace(crates) {
  const testOnly = testOnlyFiles(crates);
  const production = new Map();
  for (const scans of crates.values()) {
    for (const [file, scan] of scans) {
      if (!testOnly.has(file) && !scan.testFile) {
        production.set(file, scan);
      }
    }
  }
  const structural = addStructuralCounts(production);
  const counts = {};
  const fileMetrics = new Map();
  for (const [crateDir, scans] of crates) {
    const crate = crateDir.slice(crateDir.lastIndexOf(sep) + 1);
    const enriched = new Map(
      [...scans].map(([file, scan]) => [file, structural.get(file) ?? scan]),
    );
    for (const file of scans.keys()) {
      const entry = structural.get(file);
      if (entry?.fileMetrics) {
        const srcRel = relative(join(crateDir, "src"), file)
          .split(sep)
          .join("/");
        fileMetrics.set(`${crate}/src/${srcRel}`, entry.fileMetrics);
      }
    }
    const [crateName, total] = scanCrate(crateDir, enriched, testOnly);
    if (Object.values(total).some((count) => count > 0)) {
      counts[crateName] = total;
    }
  }
  const result = Object.fromEntries(
    Object.entries(counts).toSorted(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)),
  );
  Object.defineProperty(result, "structuralDetails", {
    value: [...structural.values()].flatMap((scan) => scan.details),
  });
  Object.defineProperty(result, "fileMetrics", {
    value: fileMetrics,
  });
  return result;
}

// A file named like a test can still be reached by a production module.
function scanFile(source) {
  return { ...scanSource(source), source };
}

/** Reads committed Rust blobs without checking out files or running base code. */
function scanTree(ref, cache) {
  const options = { maxBuffer: 64 * 1024 * 1024 };
  const entries = execFileSync(
    "git",
    ["ls-tree", "-rz", ref, "--", CRATES_DIR],
    {
      ...options,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    },
  )
    .split("\0")
    .filter(Boolean)
    .map((entry) => {
      const tab = entry.indexOf("\t");
      const [mode, type, oid] = entry.slice(0, tab).split(" ");
      const path = entry.slice(tab + 1);
      return {
        mode,
        type,
        oid,
        path,
      };
    })
    .filter((entry) => /^crates\/[^/]+\/src\/.+\.rs$/.test(entry.path));
  if (entries.length === 0) {
    throw new Error(`No Rust source files at ${ref}`);
  }
  const missing = entries.filter(({ oid }) => !cache.has(oid));
  if (missing.length > 0) {
    const blobs = execWithInput(
      "git",
      ["cat-file", "--batch", "--buffer"],
      missing.map(({ oid }) => oid).join("\n") + "\n",
      options,
    );
    let offset = 0;
    for (const { oid } of missing) {
      const end = blobs.indexOf(10, offset);
      const [actual, type, sizeText] = blobs
        .toString("utf8", offset, end)
        .split(" ");
      const size = Number(sizeText);
      if (
        actual !== oid ||
        type !== "blob" ||
        !Number.isSafeInteger(size) ||
        size < 0 ||
        end + size + 1 >= blobs.length
      ) {
        throw new Error(`Cannot read Rust blob ${oid}`);
      }
      if (!cache.has(oid)) {
        cache.set(
          oid,
          scanFile(blobs.toString("utf8", end + 1, end + 1 + size)),
        );
      }
      offset = end + size + 2;
    }
  }
  const crates = new Map();
  for (const { path, oid, mode, type } of entries) {
    if (type !== "blob" || !/^100(644|755)$/.test(mode)) {
      throw new Error(`Expected a regular Rust file: ${ref}:${path}`);
    }
    const crateDir = path.split("/").slice(0, 2).join("/");
    const scans = crates.get(crateDir) ?? new Map();
    scans.set(path, cache.get(oid));
    crates.set(crateDir, scans);
  }
  return scanWorkspace(crates);
}

function workspaceTotals(byKey) {
  const totals = emptyCounts();
  for (const counts of Object.values(byKey)) {
    for (const pattern of Object.keys(PATTERNS)) {
      totals[pattern] += counts[pattern] ?? 0;
    }
  }
  return totals;
}

/**
 * Rejects an increase in any pattern's workspace total since the merge-base.
 * Reports per-key changes, including moves between modules and crates.
 *
 * @internal Exported for testing
 */
export function compare({ measured, base, renames = new Map() }) {
  const errors = [];
  const deltas = [];
  const keys = [
    ...new Set([...Object.keys(measured), ...Object.keys(base)]),
  ].toSorted();
  for (const key of keys) {
    for (const pattern of Object.keys(PATTERNS)) {
      const now = measured[key]?.[pattern] ?? 0;
      const before = base[key]?.[pattern] ?? 0;
      if (now !== before) {
        deltas.push({ key, pattern, before, now });
      }
    }
  }
  const before = workspaceTotals(base);
  const now = workspaceTotals(measured);
  for (const pattern of Object.keys(PATTERNS)) {
    if (now[pattern] > before[pattern]) {
      errors.push(
        `workspace: ${PATTERNS[pattern]} rose from ${before[pattern]} to ${now[pattern]}; remove the new occurrences`,
      );
      errors.push(...structuralDiagnostics(measured, pattern));
    }
  }
  errors.push(
    ...compareStructuralFiles(measured.fileMetrics, base.fileMetrics, renames),
  );
  return { errors, deltas };
}

function renamedRustFiles(baseSha, headSha) {
  const renames = new Map();
  if (baseSha === headSha) {
    return renames;
  }
  const raw = execFileSync(
    "git",
    [
      "diff",
      "-z",
      "--find-renames",
      "--diff-filter=R",
      "--name-status",
      baseSha,
      headSha,
      "--",
      CRATES_DIR,
    ],
    {
      maxBuffer: 64 * 1024 * 1024,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
  const parts = raw.split("\0");
  const prefix = `${CRATES_DIR}/`;
  const isCrateSrc = /^crates\/[^/]+\/src\/.+\.rs$/;
  for (let i = 0; i + 2 < parts.length; i += 3) {
    const status = parts[i];
    const oldPath = parts[i + 1];
    const newPath = parts[i + 2];
    if (status.startsWith("R") && isCrateSrc.test(oldPath) && isCrateSrc.test(newPath)) {
      renames.set(newPath.slice(prefix.length), oldPath.slice(prefix.length));
    }
  }
  return renames;
}

function git(...args) {
  return execFileSync("git", args, {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  }).trim();
}

function commit(ref) {
  return git("rev-parse", "--verify", "--end-of-options", `${ref}^{commit}`);
}

function eventSha(value, label) {
  if (typeof value !== "string" || !/^[0-9a-f]{40}$/.test(value) || /^0+$/.test(value)) {
    throw new Error(`Missing or invalid ${label} SHA`);
  }
  try {
    return commit(value);
  } catch {
    throw new Error(`Cannot resolve ${label} SHA ${value}`);
  }
}

function revisions(args, env) {
  const head = commit("HEAD");
  if (env.GITHUB_ACTIONS !== "true") {
    if (args.length === 0) {
      return [git("merge-base", commit("refs/remotes/origin/main"), head), head];
    }
    if (args.length === 2 && args[0] === "--base" && args[1]) {
      return [commit(args[1]), head];
    }
    throw new Error("Usage: bash scripts/quality.sh [--base <commit>]");
  }

  if (args.length !== 0 || head !== eventSha(env.GITHUB_SHA, "checkout")) {
    throw new Error("Expected the GitHub event checkout and no base override");
  }
  if (git("rev-parse", "--is-shallow-repository") !== "false") {
    throw new Error("The idiom ratchet requires complete Git history in CI");
  }
  switch (env.GITHUB_EVENT_NAME) {
    case "push": {
      const event = JSON.parse(readFileSync(env.GITHUB_EVENT_PATH, "utf8"));
      if (event.ref !== "refs/heads/main" || eventSha(event.after, "push after") !== head) {
        throw new Error("Expected a main push at the event checkout");
      }
      if (typeof event.before === "string" && /^0{40}$/.test(event.before)) {
        if (git("show", "-s", "--format=%P", head) !== "") {
          throw new Error("All-zero push before SHA is only valid for a root commit");
        }
        return [head, head];
      }
      const before = eventSha(event.before, "push before");
      if (before === head) {
        throw new Error("The push before SHA must precede the pushed revision");
      }
      return [before, head];
    }
    case "pull_request": {
      const event = JSON.parse(readFileSync(env.GITHUB_EVENT_PATH, "utf8"));
      const base = eventSha(event.pull_request?.base?.sha, "PR base");
      const topic = eventSha(event.pull_request?.head?.sha, "PR head");
      const parents = git("show", "-s", "--format=%P", head).split(" ");
      if (parents.length !== 2 || parents[0] !== base || parents[1] !== topic) {
        throw new Error("Expected the PR merge commit with the event base and head as parents");
      }
      return [git("merge-base", base, topic), topic];
    }
    case "schedule":
    case "workflow_dispatch":
      if (git("show", "-s", "--format=%P", head) === "") {
        return [head, head];
      }
      return [commit("HEAD^1"), head];
    default:
      throw new Error(`Unsupported GitHub event: ${env.GITHUB_EVENT_NAME}`);
  }
}

function main(args, env) {
  const [baseSha, headSha] = revisions(args, env);
  const cache = new Map();
  const base = scanTree(baseSha, cache);
  const measured = scanTree(headSha, cache);
  const renames = renamedRustFiles(baseSha, headSha);
  console.log(`Rust idiom comparison: ${baseSha} -> ${headSha}`);
  for (const line of structuralBaseline(base)) {
    console.log(line);
  }
  const { errors, deltas } = compare({ measured, base, renames });
  console.log("Candidate workspace totals:", JSON.stringify(workspaceTotals(measured)));
  if (deltas.length === 0) {
    console.log("Rust idiom counts are unchanged.");
  } else {
    for (const { key, pattern, before, now } of deltas) {
      console.log(
        `  ${key}  ${pattern}: ${before} -> ${now} (${now > before ? "+" : ""}${now - before})`,
      );
    }
  }
  for (const error of errors) {
    console.log(error);
  }
  return errors.length === 0 ? 0 : 1;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  try {
    process.exitCode = main(process.argv.slice(2), process.env);
  } catch (error) {
    console.error(`Rust idiom check failed: ${error.message}`);
    process.exitCode = 1;
  }
}
