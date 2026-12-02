import { execFileSync } from "node:child_process";
import { closeSync, mkdtempSync, openSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Supply batch inputs as a file so the child can read them through EOF.
export function execWithInput(command, args, input, options) {
  const scratch = mkdtempSync(join(tmpdir(), "rust-quality-input-"));
  try {
    const path = join(scratch, "stdin");
    writeFileSync(path, input);
    const fd = openSync(path, "r");
    try {
      return execFileSync(command, args, { ...options, stdio: [fd, "pipe", "pipe"] });
    } finally {
      closeSync(fd);
    }
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}
