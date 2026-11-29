"""Apply a unified diff (as `curate.unified_diff` writes them) to a skill's code.

The scoped library shares fixes between arms as diffs against the version they were made on
(`Provenance.diff`). Building a starting skill for another arm = its base skill plus the shared
diffs, applied in order; a diff that no longer applies is reported, never silently dropped
(docs/tracks/scoped-library.md item 5).

Each hunk's old block (context and removed lines) is looked for exactly, first near where the
hunk says, then anywhere in the file; it must be found once. No fuzz: a hunk whose context has
changed fails with `PatchError`.
"""

from __future__ import annotations

import re

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(ValueError):
    pass


def _hunks(diff: str) -> list[tuple[int, list[str], list[str]]]:
    out: list[tuple[int, list[str], list[str]]] = []
    cur: tuple[int, list[str], list[str]] | None = None
    for line in diff.splitlines():
        if line.startswith(("--- ", "+++ ")) and cur is None:
            continue
        m = _HUNK.match(line)
        if m:
            cur = (int(m.group(1)) - 1, [], [])
            out.append(cur)
            continue
        if cur is None or line.startswith("\\"):
            continue
        tag, body = (line[:1], line[1:]) if line else (" ", "")
        if tag == " ":
            cur[1].append(body)
            cur[2].append(body)
        elif tag == "-":
            cur[1].append(body)
        elif tag == "+":
            cur[2].append(body)
    return out


def _find(lines: list[str], block: list[str], hint: int) -> list[int]:
    n = len(block)
    if n == 0:
        return [min(max(hint, 0), len(lines))]
    hits = [i for i in range(len(lines) - n + 1) if lines[i:i + n] == block]
    near = [i for i in hits if abs(i - hint) <= 3]
    return near[:1] if len(near) == 1 else hits


def apply_diff(code: str, diff: str) -> str:
    """`code` with `diff` applied. Raises PatchError if a hunk does not apply exactly once."""
    hunks = _hunks(diff)
    if not hunks:
        raise PatchError("empty diff")
    lines = code.split("\n")
    shift = 0
    for k, (start, old, new) in enumerate(hunks):
        hits = _find(lines, old, start + shift)
        if len(hits) != 1:
            what = "not found" if not hits else f"found {len(hits)} times"
            raise PatchError(f"hunk {k + 1} ({old[:1] or new[:1]}...): old text {what}")
        i = hits[0]
        lines[i:i + len(old)] = new
        shift += len(new) - len(old)
    return "\n".join(lines)


def apply_all(code: str, diffs: list[tuple[str, str]]) -> tuple[str, list[str], list[tuple[str, str]]]:
    """Apply `(id, diff)` pairs in order. Returns the code, the ids applied, and (id, error) for
    those that did not apply (skipped; later ones still tried)."""
    done, failed = [], []
    for lid, d in diffs:
        try:
            code = apply_diff(code, d)
            done.append(lid)
        except PatchError as e:
            failed.append((lid, str(e)))
    return code, done, failed
