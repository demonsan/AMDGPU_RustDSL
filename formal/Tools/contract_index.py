#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Adapted from mlc-ai/tx-verify (Tools/contract_index.py).
"""Generate and check the Core/Assumption rule index in formal/Core/README.md."""

import argparse
import re
import sys
from pathlib import Path

FORMAL_ROOT = Path(__file__).resolve().parents[1]
README_PATH = FORMAL_ROOT / "Core" / "README.md"
BEGIN = "<!-- BEGIN CONTRACT INDEX -->"
END = "<!-- END CONTRACT INDEX -->"

RULE_PREFIXES = ("PROG", "THREAD", "PROTO", "ERR", "CORRECT", "ASM")
BARE_IDS = ("CORRECT",)
RULE_RE = re.compile(
    r"^/-\!\s+##\s+((?:" + "|".join(RULE_PREFIXES) + r")-[A-Z0-9-]+|" + "|".join(BARE_IDS) + r")\s+—\s+(.+)$"
)
REQUIRED_FIELDS = ("Statement", "Defs", "Source", "Direction")

FILES = [
    "Core/Data.lean",
    "Core/SharedLifetime.lean",
    "Core/AsmLifetime.lean",
    "Core/Correctness.lean",
    "Assumption/Ledger.lean",
]


def extract_entries() -> list[tuple[str, str, str, str, str]]:
    entries: list[tuple[str, str, str, str, str]] = []
    seen_ids: set[str] = set()
    for rel in FILES:
        path = FORMAL_ROOT / rel
        if not path.exists():
            raise SystemExit(f"missing model file: {rel}")
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            m = RULE_RE.match(lines[i].strip())
            if not m:
                i += 1
                continue
            rule_id, title = m.group(1), m.group(2).strip()
            if rule_id in seen_ids:
                raise SystemExit(f"{rel}:{i+1}: duplicate rule id {rule_id}")
            seen_ids.add(rule_id)
            block_lines: list[str] = []
            i += 1
            while i < len(lines) and "-/" not in lines[i]:
                block_lines.append(lines[i])
                i += 1
            block = "\n".join(block_lines)
            fields: dict[str, str] = {}
            cur_key: str | None = None
            for bl in block_lines:
                fm = re.match(r"^([A-Z][A-Za-z]*):\s*(.*)$", bl)
                if fm:
                    cur_key = fm.group(1)
                    fields[cur_key] = fm.group(2).strip()
                elif cur_key is not None and bl.strip():
                    fields[cur_key] = (fields[cur_key] + " " + bl.strip()).strip()
            for req in REQUIRED_FIELDS:
                if req not in fields:
                    raise SystemExit(f"{rel}: rule {rule_id} missing required field `{req}:`")
            decl_re = re.compile(r"^\s*(?:private\s+|protected\s+)?(?:def|abbrev|structure|inductive|theorem|class)\s+([A-Za-z0-9_.']+)\b", re.MULTILINE)
            defined_names = set(decl_re.findall(text))
            for raw_def in fields["Defs"].split(","):
                dname = raw_def.strip()
                if not dname:
                    continue
                short = dname.split(".")[-1]
                if dname not in defined_names and short not in defined_names:
                    raise SystemExit(
                        f"{rel}: rule {rule_id} lists `{dname}` in `Defs:`, which is not declared in {rel}"
                    )
            entries.append((rule_id, title, rel, fields["Defs"], fields["Direction"]))
    return entries


def render_table(entries: list[tuple[str, str, str, str, str]]) -> str:
    rows = [
        "| Rule ID | Title | File | Definitions | Direction |",
        "| --- | --- | --- | --- | --- |",
    ]
    for rid, title, rel, defs, direction in entries:
        rows.append(f"| `{rid}` | {title} | `{rel}` | `{defs}` | `{direction}` |")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if Core/README.md index is stale")
    args = ap.parse_args()

    entries = extract_entries()
    table = render_table(entries)
    content = README_PATH.read_text(encoding="utf-8")
    if BEGIN not in content or END not in content:
        raise SystemExit(f"{README_PATH} missing {BEGIN} / {END} markers")
    pre, rest = content.split(BEGIN, 1)
    _, post = rest.split(END, 1)
    updated = f"{pre}{BEGIN}\n\n{table}\n\n{END}{post}"
    if args.check:
        if content != updated:
            sys.stderr.write("formal/Core/README.md contract index is out of date; run formal/Tools/contract_index.py\n")
            return 1
        print(f"verified {len(entries)} contract rules across {len(FILES)} model files: OK")
        return 0
    README_PATH.write_text(updated, encoding="utf-8", newline="\n")
    print(f"wrote {len(entries)} contract rules to {README_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
