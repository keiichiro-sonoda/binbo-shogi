#!/usr/bin/env python3
"""Check that docs/PROJECT_MAP.md's ledger (§4) and re-test index (§5) agree.

Every ledger row has a fixed ID (T01, S03, ...) and a 見直す column of tags; every tag is a §5 heading. A row's ID must
be listed under each of its tags in §5, and every ID listed under a §5 heading must carry that tag in §4.

    python3 scripts/check_project_map.py [path]      exit 0 = consistent, 1 = problems listed
    python3 scripts/check_project_map.py selftest    the public / private split (no files needed)

The non-public appendix private/PROJECT_MAP_private.md (only in the maintainer's checkout, 2026-12-01) holds the rows
that are not published yet, with its own §4 and §5 in the same form. When no path is given and the appendix exists,
each file is checked on its own and no ID may be in both. A path given on the command line is checked alone.
"""

import re
import sys
from pathlib import Path

ID = re.compile(r"\b[TSBFADX]\d\d[a-z]?\b")


def section(text, start, end):
    s = text.index(start)
    return text[s:text.index(end, s)]


def check(text):
    """(ids, problems) for one file's §4 ledger and §5 index."""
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
    return tags_of, problems, listed


def run(paths):
    seen, bad = {}, 0
    for path in paths:
        tags_of, problems, listed = check(Path(path).read_text(encoding="utf-8"))
        for rid in tags_of:
            if rid in seen:
                problems.append(f"{rid} is in both {seen[rid]} and {path}")
            seen.setdefault(rid, path)
        for p in problems:
            print(p)
        name = Path(path).name
        print(f"{name}: {len(tags_of)} ledger rows, {len(listed)} index headings, {len(problems)} problems")
        bad += len(problems)
    return 1 if bad else 0


def selftest():
    import tempfile
    def doc(rows, index):
        return ("# m\n\n## 4. ledger\n| ID | x | 見直す |\n|---|---|---|\n" + "".join(f"| {r} | . | {t} |\n" for r, t in rows)
                + "\n## 5. index\n" + "".join(f"### {t}\n{' '.join(ids)}\n" for t, ids in index) + "\n## 6. end\n")
    bad = []
    with tempfile.TemporaryDirectory() as d:
        pub, priv = Path(d) / "pub.md", Path(d) / "priv.md"
        pub.write_text(doc([("T01", "a")], [("a", ["T01"])]), encoding="utf-8")
        priv.write_text(doc([("T02", "a")], [("a", ["T02"])]), encoding="utf-8")
        if run([pub, priv]) != 0:
            bad.append("consistent public and private files failed")
        priv.write_text(doc([("T01", "a")], [("a", ["T01"])]), encoding="utf-8")
        if run([pub, priv]) != 1:
            bad.append("an ID in both files passed")
        pub.write_text(doc([("T01", "a")], [("a", ["T01", "T02"])]), encoding="utf-8")
        if run([pub]) != 1:
            bad.append("the public index listing a private-only ID passed")
    print("CHECK_PROJECT_MAP_SELFTEST " + ("FAIL " + "; ".join(bad) if bad else "PASS"))
    return 1 if bad else 0


def main():
    if sys.argv[1:2] == ["selftest"]:
        return selftest()
    if len(sys.argv) > 1:
        return run([sys.argv[1]])
    root = Path(__file__).resolve().parent.parent
    paths = [root / "docs/PROJECT_MAP.md"]
    if (root / "private/PROJECT_MAP_private.md").is_file():
        paths.append(root / "private/PROJECT_MAP_private.md")
    return run(paths)


if __name__ == "__main__":
    sys.exit(main())
