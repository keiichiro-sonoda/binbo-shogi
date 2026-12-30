#!/usr/bin/env python3
"""公開する範囲の一覧 (tools/publish/manifest.txt) を読み, パスを public / private / pending に分ける。

    python3 tools/publish/manifest.py check            追跡している全パス (git ls-files) が一覧のどれかに当たるか。
                                                        当たらない・決められない (同じ強さで区分が食い違う) ものを出し,
                                                        0 件なら MANIFEST CHECK PASS (終了 0), あれば FAIL (終了 1)
    python3 tools/publish/manifest.py classify PATH...  パスごとに区分と当たった規則を出す
    python3 tools/publish/manifest.py list public|private|pending   追跡している中でその区分のパス
    python3 tools/publish/manifest.py selftest          規則の読み方の試験 (ネットワークなし, 0.1 秒ほど)

一覧の書き方 (1 行 1 規則, # から後ろは注釈):
    public  <glob>      公開版と同じ中身に保つ
    private <glob>      公開版に入れない
    pending <glob>      まだ決めていない (判断待ち)
glob: `**` は / をまたいで何でも, `*` は / 以外の何文字でも, `?` は / 以外の 1 文字。パス全体と照らす。
より細かい規則が勝つ: 1) 記号のない (パスそのものの) 規則が glob に勝つ, 2) glob どうしは記号でない文字の多い方が勝つ。
同じ強さで区分が違う 2 つの規則が当たるパスは「決められない」として check で出す。
ほかの道具 (push の検査, 公開の道具) は load_rules() と classify() を import して使う。
"""
import re
import subprocess
import sys
from pathlib import Path

CLASSES = ("public", "private", "pending")
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "tools/publish/manifest.txt"


class Rule:
    __slots__ = ("cls", "glob", "line", "regex", "strength")

    def __init__(self, cls, glob, line):
        self.cls, self.glob, self.line = cls, glob, line
        self.regex = re.compile(glob_to_regex(glob))
        wild = any(c in glob for c in "*?")
        self.strength = (0 if wild else 1, len(re.sub(r"[*?]", "", glob)))


def glob_to_regex(glob):
    out, i = [], 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return "\\A" + "".join(out) + "\\Z"


def parse(text, name="manifest"):
    """一覧の文から規則の並びを作る。書き損じは ValueError。"""
    rules, seen = [], {}
    for n, raw in enumerate(text.splitlines(), 1):
        body = raw.split("#", 1)[0].strip()
        if not body:
            continue
        parts = body.split()
        if len(parts) != 2 or parts[0] not in CLASSES:
            raise ValueError(f"{name}:{n}: 「<public|private|pending> <glob>」の形でない: {raw!r}")
        cls, glob = parts
        if glob.startswith("/") or glob.endswith("/") or "//" in glob or glob in (".", ".."):
            raise ValueError(f"{name}:{n}: glob はリポジトリの頭からの相対で, / で始めも終わりもしない: {glob!r}")
        if glob in seen:
            raise ValueError(f"{name}:{n}: 同じ glob が {seen[glob]} 行目にもある: {glob!r}")
        seen[glob] = n
        rules.append(Rule(cls, glob, n))
    return rules


def load_rules(path=MANIFEST):
    path = Path(path)
    return parse(path.read_text(encoding="utf-8"), str(path))


def classify(rules, path):
    """(区分, 勝った規則) を返す。当たらなければ (None, None), 決められなければ ("ambiguous", [規則...])。"""
    hits = [r for r in rules if r.regex.match(path)]
    if not hits:
        return None, None
    best = max(r.strength for r in hits)
    top = [r for r in hits if r.strength == best]
    if len({r.cls for r in top}) > 1:
        return "ambiguous", top
    return top[0].cls, top[0]


def tracked(root=ROOT):
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def cmd_check(rules, paths):
    miss, amb, count = [], [], {c: 0 for c in CLASSES}
    for p in paths:
        cls, why = classify(rules, p)
        if cls is None:
            miss.append(p)
        elif cls == "ambiguous":
            amb.append((p, why))
        else:
            count[cls] += 1
    for p in miss:
        print(f"NG  どの規則にも当たらない: {p}")
    for p, top in amb:
        print(f"NG  決められない: {p} ({', '.join(f'{r.cls} {r.glob} (行 {r.line})' for r in top)})")
    unused = [r for r in rules if not any(r.regex.match(p) for p in paths)]
    for r in unused:
        print(f"注  どのパスにも当たらない規則 (行 {r.line}): {r.cls} {r.glob}")
    bad = len(miss) + len(amb)
    print(f"MANIFEST CHECK {'FAIL' if bad else 'PASS'} ({len(paths)} パス: public {count['public']}, "
          f"private {count['private']}, pending {count['pending']}, 当たらない {len(miss)}, 決められない {len(amb)}; "
          f"規則 {len(rules)}, 当たらない規則 {len(unused)})")
    return 1 if bad else 0


def selftest():
    text = """
# 注釈
public  docs/**
private docs/secret_*      # 名前の型
pending docs/notes/**
public  docs/notes/README.md  # パスそのものが勝つ
public  reports/**
private reports/*draft*
pending reports/task999_*
public  **/README.md
private a/*/x.md
pending a/b/*.md
"""
    rules = parse(text)
    want = {
        "docs/kp_spec.md": "public",
        "docs/sub/deep/file.md": "public",
        "docs/secret_prep.md": "private",
        "docs/sub/secret_prep.md": "public",      # * は / をまたがない
        "docs/notes/net_shape.md": "pending",
        "docs/notes/README.md": "public",
        "reports/morning_draft_example.md": "private",
        "reports/task999_example.md": "pending",
        "reports/task998_example.md": "public",
        "README.md": "public",                        # **/ は 0 段でもよい
        "src/README.md": "public",
        "src/main.rs": None,
        "docsX/a.md": None,                           # docs/** は docsX に当たらない
        "a/b/x.md": "ambiguous",                      # a/*/x.md と a/b/*.md は記号でない文字が同じ数で区分が違う
    }
    bad = 0
    for p, w in want.items():
        got, _ = classify(rules, p)
        if got != w:
            bad += 1
            print(f"NG selftest: {p}: {got} (期待 {w})")
    for broken in ("publik a/**", "public", "public a b", "public /a", "public a/", "public a\npublic a"):
        try:
            parse(broken)
        except ValueError:
            continue
        bad += 1
        print(f"NG selftest: 書き損じを通した: {broken!r}")
    rc = cmd_check(parse("public x/**\nprivate y\n"), ["x/1", "x/2"])
    if rc != 0:
        bad += 1
        print("NG selftest: 全部当たるのに check が失敗")
    rc = cmd_check(parse("public x/**\n"), ["x/1", "z"])
    if rc != 1:
        bad += 1
        print("NG selftest: 当たらないパスがあるのに check が通った")
    print(f"MANIFEST SELFTEST {'FAIL' if bad else 'PASS'}")
    return 1 if bad else 0


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    cmd = argv[0]
    if cmd in ("selftest", "--selftest"):
        return selftest()
    rules = load_rules()
    if cmd == "check":
        return cmd_check(rules, tracked())
    if cmd == "classify":
        for p in argv[1:]:
            cls, why = classify(rules, p)
            if cls is None:
                print(f"none\t{p}")
            elif cls == "ambiguous":
                print(f"ambiguous\t{p}\t" + "; ".join(f"{r.cls} {r.glob}" for r in why))
            else:
                print(f"{cls}\t{p}\t{why.glob} (行 {why.line})")
        return 0
    if cmd == "list" and len(argv) == 2 and argv[1] in CLASSES:
        for p in tracked():
            if classify(rules, p)[0] == argv[1]:
                print(p)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
