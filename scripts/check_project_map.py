#!/usr/bin/env python3
"""Check that docs/PROJECT_MAP.md's ledger (§4) and re-test index (§5) agree.

Every ledger row has a fixed ID (T01, S03, ...) and a 見直す column of tags; every tag is a §5 heading. A row's ID must
be listed under each of its tags in §5, and every ID listed under a §5 heading must carry that tag in §4.

    python3 scripts/check_project_map.py [path]      exit 0 = consistent, 1 = problems listed
"""

import re
import sys
from pathlib import Path

ID = re.compile(r"\b[TSBFADX]\d\d[a-z]?\b")


def section(text, start, end):
    s = text.index(start)
    return text[s:text.index(end, s)]


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "docs/PROJECT_MAP.md")
    text = path.read_text(encoding="utf-8")
    ledger = section(text, "\n## 4.", "\n## 5.")
    index = section(text, "\n## 5.", "\n## 6.")

    tags_of, problems, col = {}, [], None
    for line in ledger.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if "見直す" in cells:
            col = cells.index("見直す")
            continue
        if not ID.fullmatch(cells[0]):
            continue
        if cells[0] in tags_of:
            problems.append(f"duplicate ID {cells[0]}")
        tags_of[cells[0]] = {t.strip() for t in cells[col].split(",") if t.strip()}

    listed = {}
    for block in re.split(r"\n### ", index)[1:]:
        tag = re.split(r"[ \n(]", block, 1)[0]
        listed[tag] = set(ID.findall(block))

    for rid, tags in tags_of.items():
        for t in tags:
            if t not in listed:
                problems.append(f"{rid}: tag '{t}' has no §5 heading")
            elif rid not in listed[t]:
                problems.append(f"{rid}: tagged '{t}' but not listed under it in §5")
    for t, ids in listed.items():
        for rid in ids:
            if rid not in tags_of:
                problems.append(f"§5 '{t}' lists {rid}, which is not a ledger ID")
            elif t not in tags_of[rid]:
                problems.append(f"§5 '{t}' lists {rid}, but the row is not tagged '{t}'")

    for p in problems:
        print(p)
    print(f"{len(tags_of)} ledger rows, {len(listed)} index headings, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
