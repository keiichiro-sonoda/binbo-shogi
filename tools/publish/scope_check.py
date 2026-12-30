#!/usr/bin/env python3
"""公開する範囲の検査 (段 3)。push の検査 (tools/push/prepush_check.py) から呼ばれ, 引っかかると push が止まる (2026-12-27 から)。

    python3 tools/publish/scope_check.py range A B   A..B で変わったパスを見る (push の検査が呼ぶ形)
    python3 tools/publish/scope_check.py full [REV]  REV (既定 HEAD) の public のファイルの全文を見る (今の状態の数え)
    python3 tools/publish/scope_check.py selftest    止まるべき例と通るべき例 (一時の git リポジトリで, 0.3 秒ほど)

見るもの (一覧 tools/publish/manifest.txt は終点のコミットのものを使う):
  (a) unclassified  A..B で足した・変えたパスが, 一覧のどれにも当たらないか, 決められない
  (b) lint          public のパスに足した行に, 公開版の門番 tools/publish_lint.py の P1 (鍵), P2 (個人のパス・メール・IP),
                    P3 (非公開の語。一覧 <git の共通ディレクトリ>/info/publish-denylist が無ければ「検査できない」と出す),
                    P5 (会話ログ・作業場所へのポインタ) が当たる。増えた・変わった public のパスに P6 (公開しない
                    パス・重みやデータ) と P7 (バイナリ) が当たる
  (c) hash          public のパスに足した行の 7〜40 桁の 16 進が, このリポジトリでコミットに解決できる (公開版の P4)
  (d) ref           public のパスに足した行の, パスの形をした参照 (docs/…, reports/… など) が, 終点のツリーにあって
                    public でないパスを指す。許す参照は tools/publish/ref_allow.txt (1 行 1 glob, 指す先のパス)
range は, 止めないが増えすぎないように見る数も note で知らせる (2026-12-28): 新しい未決 (pending) のファイルと一覧の行の数,
そのうち理由 (行の # か, すぐ上のまとまりの # の行) の無い行の数, ref_allow.txt の #@later の登録だけで通した新しい参照の数。
差分は A..B の最後の差だけを見る (非公開版の履歴は公開しない。公開の道具が写すのは終点のファイルの中身だけ)。
見つけた値そのもの (語, アドレス, 鍵) は出さない。最後の行は
  PUBLISH_SCOPE_SUMMARY unclassified=N lint=N hash=N ref=N notes=N
で, 終了コードは 0 (検査できた) か 2 (道具が止まった)。止めるかどうかは呼ぶ側が決める。
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import manifest  # noqa: E402
import publish_lint  # noqa: E402

EMPTY_TREE = publish_lint.EMPTY_TREE
MANIFEST_PATH = "tools/publish/manifest.txt"
REF_ALLOW_PATH = "tools/publish/ref_allow.txt"
REF_TOPS = ("docs", "reports", "tools", "experiments", "scripts", "trainer", "src", "tests", "private", "infra",
            "engines_patches", ".claude", ".githooks", "LICENSES")
REF = re.compile(r"(?<![\w./~-])((?:" + "|".join(re.escape(t) for t in REF_TOPS) + r")/[\w./+-]*[\w/])")
ROOT_REF = re.compile(r"(?<![\w./~-])([A-Z][A-Za-z0-9_]*\.md)(?![A-Za-z0-9_])")
LINK = re.compile(r"\]\(\s*(?:<([^<>\n]+)>|((?:[^()\s<>]|\([^()\s<>]*\))+))(?:\s+\"[^\"]*\")?\s*\)")
#                  [t](x), [t](<x y>), [t](x "title"), [t](a(b).md)
REFDEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(?:<([^<>\n]+)>|(\S+))")   # [label]: target (a reference-style link)
EXT = re.compile(r"\.(?:md|py|sh|tsv|json|txt|rs|toml|html|csv|yaml|yml|jsonl)(?![A-Za-z0-9])")


def git(root, *args, binary=False):
    r = subprocess.run(["git", "--literal-pathspecs", "-C", str(root), "-c", "core.quotePath=false", *args],
                       capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode("utf-8", "surrogateescape")


def tree_paths(root, rev):
    out = git(root, "ls-tree", "-r", "-z", "--name-only", rev, binary=True).decode("utf-8", "surrogateescape")
    return [p for p in out.split("\0") if p]


def load_at(root, rev, path):
    try:
        return git(root, "show", f"{rev}:{path}")
    except subprocess.CalledProcessError:
        return None


class Ctx:
    def __init__(self, root, rev):
        self.root, self.rev = root, rev
        text = load_at(root, rev, MANIFEST_PATH)
        self.rules = manifest.parse(text, MANIFEST_PATH) if text is not None else None
        allow = load_at(root, rev, REF_ALLOW_PATH) or ""
        # sections: "#@keep" (the target stays non-public; the default) and "#@later" (to be published later; the
        # publish tool still stops on these until the target is public)
        self.ref_allow, self.ref_allow_keep, later = [], [], False
        for n, l in enumerate(allow.splitlines(), 1):
            tag = l.strip()
            if tag.startswith("#@"):
                later = tag == "#@later"
                continue
            g = l.split("#", 1)[0].strip()
            if g:
                r = manifest.Rule("public", g, n)
                self.ref_allow.append(r)
                if not later:
                    self.ref_allow_keep.append(r)
        self.paths = set(tree_paths(root, rev))
        self.dirs = {}
        for p in self.paths:
            parts = p.split("/")
            for i in range(1, len(parts)):
                self.dirs.setdefault("/".join(parts[:i]), []).append(p)
        self.cache = {}
        self.later = []

    def cls(self, path):
        if path not in self.cache:
            self.cache[path] = manifest.classify(self.rules, path)[0]
        return self.cache[path]

    def target_class(self, ref):
        """指す先の区分: public / nonpublic / None (ツリーに無い・決めない)。"""
        ref = ref.rstrip("/.")
        if ref in self.paths:
            return "public" if self.cls(ref) == "public" else "nonpublic"
        if ref in self.dirs:
            return "public" if any(self.cls(p) == "public" for p in self.dirs[ref]) else "nonpublic"
        return None

    def ref_allowed(self, ref):
        return any(r.regex.match(ref.rstrip("/.")) for r in self.ref_allow)


def safe(text, words):
    """A path or reference for output: masked when it holds a secret shape, an address, a user path or a private
    word (the push check's masking applies again on top); control characters escaped (code r1 high 1)."""
    low = text.lower()
    if any(w.lower() in low for w in words) or any(rx.search(text) for _, rx in publish_lint.SECRETS) \
            or publish_lint.IPV4[1].search(text) or publish_lint.USER_PATH[1].search(text) \
            or re.search(r"\.ts\.net|fd7a:115c:a1e0", text, re.I) or publish_lint.EMAIL[1].search(text) \
            or re.search(r"(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])", text, re.I) or any(rx.search(text) for _, rx in publish_lint.POINTERS):
        return "<伏せたパス>"
    return "".join(ch if ch.isprintable() else repr(ch)[1:-1] for ch in text)


def candidates(ref):
    """The reference as written, and each prefix that ends at a file extension (`docs/a.mdを参照` -> `docs/a.md`)."""
    out = [ref]
    out += [ref[:m.end()] for m in EXT.finditer(ref)]
    return list(dict.fromkeys(out))


def link_target(path, raw):
    """A Markdown link's target relative to the repository root, or None (a URL, an anchor, outside the tree)."""
    from urllib.parse import unquote
    t = unquote(raw.split("#", 1)[0])
    if not t or re.match(r"^[a-z][a-z0-9+.-]*:", t, re.I) or t.startswith(("/", "~")):
        return None
    base = path.rsplit("/", 1)[0] if "/" in path else ""
    parts = []
    for seg in (base.split("/") if base else []) + t.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if not parts:
                return None
            parts.pop()
        else:
            parts.append(seg)
    return "/".join(parts) or None


def denylist(root):
    try:
        return publish_lint.load_denylist(Path(root), None), None
    except publish_lint.SetupError:
        return [], "P3 (非公開の語) は検査できない: このクローンに非公開の語の一覧が無い"


def line_checks(ctx, path, lineno, text, words, out):
    at = f"{safe(path, words)}:{lineno}"
    for rule, _, what in publish_lint.line_findings(path, at, text, words, is_message=False):
        out.append(("lint", at, f"{rule} {what.split(' (', 1)[0]}"))   # 当たった値は出さない
    hexes = publish_lint.HEX.findall(text)
    links = list(LINK.finditer(text)) + list(REFDEF.finditer(text))
    refs = [[c] for m in links if (c := link_target(path, m.group(1) or m.group(2)))]
    bare = REFDEF.sub("", LINK.sub("]()", text))   # a link's target is read once, relative to the file (code r2 mid 3)
    refs += [candidates(m.group(1)) for m in REF.finditer(bare)]
    refs += [[m.group(1)] for m in ROOT_REF.finditer(bare)]
    for cands in refs:
        for ref in cands:
            if any(c in ref for c in "*?<>{}"):
                continue
            tc = ctx.target_class(ref)
            if tc is None:
                continue
            if tc == "nonpublic" and ctx.ref_allowed(ref) and not any(r.regex.match(ref.rstrip("/.")) for r in ctx.ref_allow_keep):
                ctx.later.append(at)      # let through only because ref_allow.txt lists it under #@later
            if tc == "nonpublic" and not ctx.ref_allowed(ref):
                out.append(("ref", at, f"public でないパスを指す: {safe(ref, words)}"))
            break
    return [(at, h) for h in hexes]


def binary_paths(root, rev, paths):
    """The paths git itself takes as binary at rev (the same test as the range's --numstat; code r2 mid 4)."""
    if not paths:
        return set()
    out = git(root, "diff", "--numstat", "-z", "--no-renames", "--no-color", EMPTY_TREE, rev, "--", *paths,
              binary=True).decode("utf-8", "surrogateescape")      # -z: names unquoted (code r3 mid 3)
    return {rec.split("\t", 2)[2] for rec in out.split("\0") if rec.startswith("-\t-\t")}


def file_checks(ctx, p, words, out, sites, binary):
    """The whole file: P6 by its path, P7 if binary, else every line (full, and a path made public by the list)."""
    out += [("lint", safe(w, words), f"{r} {what}") for r, w, what in publish_lint.path_findings(f"A\t{p}", "")]
    data = git(ctx.root, "show", f"{ctx.rev}:{p}", binary=True)
    if p in binary:
        out.append(("lint", safe(p, words), "P7 バイナリなので中身を検査できない"))
        return
    for n, line in enumerate(data.decode("utf-8", "surrogateescape").splitlines(), 1):
        sites += line_checks(ctx, p, n, line, words, out)


def resolve_commits(root, sites, out):
    hits = publish_lint.private_commits(Path(root), (h for _, h in sites))
    for at, h in sites:
        if h in hits:
            out.append(("hash", at, f"このリポジトリのコミットに解決できる 16 進 ({len(h)} 桁)"))


def pending_lines(text):
    """{(the glob of a pending line, whether a reason stands with it)}: a # on the line, or a comment line above its block."""
    out, above = set(), False
    for line in (text or "").splitlines():
        t = line.strip()
        if not t or t.startswith("#"):
            above = t.startswith("#")
        elif t.split()[0] == "pending" and len(t.split()) > 1:
            out.add((t.split()[1], above or "#" in t))
    return out


def new_pending(ctx, root, a, b, old_text):
    """What the check lets through but should not grow unseen (the author, 2026-12-28): notes, never a finding."""
    added = git(root, "diff", "--name-only", "-z", "--no-renames", "--diff-filter=A", a, b,
                binary=True).decode("utf-8", "surrogateescape").split("\0")
    n = sum(1 for p in added if p and ctx.cls(p) == "pending")
    known = {g for g, _ in pending_lines(old_text)}
    lines = [(g, why) for g, why in pending_lines(load_at(root, b, MANIFEST_PATH)) if g not in known]
    out = []
    if n or lines:
        out.append(f"未決 (pending) が増えた: 新しいファイル {n} 本, 一覧の新しい行 {len(lines)} 行 "
                   f"(うち理由の無い行 {sum(1 for _, why in lines if not why)})")
    if ctx.later:
        out.append(f"「あとで public にする」の登録で通した新しい参照 {len(ctx.later)} か所")
    return out


def check_range(root, a, b):
    out, notes, ctx, old_text = check_added(root, a, b)
    if ctx.rules is not None:
        notes += new_pending(ctx, root, a, b, old_text)
    return out, notes


def check_added(root, a, b):
    ctx = Ctx(root, b)
    out, notes = [], []
    if ctx.rules is None:
        notes.append(f"終点に {MANIFEST_PATH} が無いので検査しない")
        return out, notes, ctx, None
    words, why = denylist(root)
    if why:
        notes.append(why)
    names = git(root, "diff", "--name-status", "-z", "--no-renames", "--diff-filter=ACMRT", a, b,
                binary=True).decode("utf-8", "surrogateescape").split("\0")
    changed = [names[i + 1] for i in range(0, len(names) - 1, 2) if names[i]]
    public = []
    for p in changed:
        c = ctx.cls(p)
        if c is None:
            out.append(("unclassified", safe(p, words), "一覧のどれにも当たらない (public / private / pending を 1 行書く)"))
        elif c == "ambiguous":
            out.append(("unclassified", safe(p, words), "同じ強さの規則で区分が食い違う"))
        elif c == "public":
            public.append(p)
    # a path the list made public in this range (its text unchanged) is checked whole (code r1 mid 2)
    old_text = load_at(root, a, MANIFEST_PATH)
    old_rules = manifest.parse(old_text, MANIFEST_PATH) if old_text is not None else None
    sites = []
    promoted = sorted(p for p in ctx.paths if ctx.cls(p) == "public"
                      and (old_rules is None or manifest.classify(old_rules, p)[0] != "public"))
    binary = binary_paths(root, b, promoted)
    for p in promoted:                    # changed or not: the whole file (code r2 mid 2)
        file_checks(ctx, p, words, out, sites, binary)
    public = [p for p in public if p not in set(promoted)]
    if not public:
        resolve_commits(root, sites, out)
        return out, notes, ctx, old_text
    status = git(root, "diff", "--name-status", "--no-renames", "--no-color", a, b, "--", *public)
    out += [("lint", safe(w, words), f"{r} {what}") for r, w, what in publish_lint.path_findings(status, "")]
    numstat = git(root, "diff", "--numstat", "--no-renames", "--no-color", a, b, "--", *public)
    out += [("lint", safe(w, words), f"{r} {what}") for r, w, what in publish_lint.binary_findings(numstat, "")]
    text = git(root, "diff", "--unified=0", "--no-renames", "--no-color", "--no-ext-diff", "--no-textconv",
               a, b, "--", *public)
    for path, lineno, line in publish_lint.parse_added_lines(text):
        sites += line_checks(ctx, path, lineno, line, words, out)
    resolve_commits(root, sites, out)
    return out, notes, ctx, old_text


def check_full(root, rev):
    ctx = Ctx(root, rev)
    out, notes = [], []
    if ctx.rules is None:
        notes.append(f"{rev} に {MANIFEST_PATH} が無い")
        return out, notes
    words, why = denylist(root)
    if why:
        notes.append(why)
    sites = []
    pubs = sorted(p for p in ctx.paths if ctx.cls(p) == "public")
    binary = binary_paths(root, rev, pubs)
    for p in sorted(ctx.paths):
        c = ctx.cls(p)
        if c in (None, "ambiguous"):
            out.append(("unclassified", safe(p, words), "一覧で決まらない"))
        elif c == "public":
            file_checks(ctx, p, words, out, sites, binary)
    resolve_commits(root, sites, out)
    return out, notes


def report(out, notes, limit=None):
    kinds = ("unclassified", "lint", "hash", "ref")
    shown = out if limit is None else out[:limit]
    for kind, at, what in shown:
        print(f"PUBLISH_SCOPE {kind} {at}: {what}")
    if limit is not None and len(out) > limit:
        print(f"PUBLISH_SCOPE ... ほか {len(out) - limit} 件")
    for n in notes:
        print(f"PUBLISH_SCOPE note {n}")
    counts = " ".join(f"{k}={sum(1 for x in out if x[0] == k)}" for k in kinds)
    print(f"PUBLISH_SCOPE_SUMMARY {counts} notes={len(notes)}")


def selftest():
    """Cases that must be caught and cases that must pass, in a throwaway git repository. The shapes that must be
    caught (keys, addresses, private words) are put together here from pieces, so this file holds none as a line."""
    bad = []
    j = ".".join
    word = "zq" + "xprivword"                                  # a private word for P3 (the temporary list holds it)
    key = "gh" + "p_" + "A1b2C3d4" * 4 + "Z9y8"                # P1: a GitHub token shape (36 after the prefix)
    user = "/" + "home/someone"                                # P2: a user path
    ptr = "claude" + ".ai/code/" + "abcdefgh12345678"         # P5: a conversation URL
    mailf = "docs/mail" + "@" + "exam.ple.md"                   # a private file whose name has an address shape
    wtf = "docs/.codex" + "/worktrees/" + "fixture123/notes.md"  # a private file under a worktree-shaped path
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                   GIT_COMMITTER_EMAIL="t@t", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)

        def run(*a):
            subprocess.run(["git", "-C", d, *a], check=True, capture_output=True, env=env)

        def write(rel, text):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            (p.write_bytes if isinstance(text, bytes) else lambda t: p.write_text(t, encoding="utf-8"))(text)

        def head():
            return git(root, "rev-parse", "HEAD").strip()

        def commit(msg):
            run("add", "-A")
            run("commit", "-q", "-m", msg)
            return head()

        def kinds(out):
            return sorted({k for k, _, _ in out})

        run("init", "-q", "-b", "main")
        (root / ".git/info").mkdir(parents=True, exist_ok=True)
        (root / ".git/info/publish-denylist").write_text(word + "\n", encoding="utf-8")
        write(MANIFEST_PATH, "public tools/publish/**\npublic reports/**\nprivate reports/night_*\n"
                             "pending reports/task9*\npublic docs/pub.md\nprivate docs/priv.md\n"
                             "private docs/内規.md\nprivate docs/簡単?な手順.md\npending docs/later.md\n"
                             "public tests/[ab].md\nprivate tests/a.md\nprivate docs/allowed_priv.md\n"
                             "private tools/publish/ref_allow.txt\npublic reports/docs/guide.md\n"
                             "private docs/guide.md\npublic R.md\nprivate " + mailf + "\n"
                             "pending docs/still.md\n")
        write(REF_ALLOW_PATH, "docs/allowed_priv.md\n")
        for f in ("docs/pub.md", "docs/priv.md", "docs/内規.md", "docs/簡単 な手順.md", "docs/allowed_priv.md",
                  "reports/docs/guide.md", "docs/guide.md", mailf):
            write(f, "x\n")
        write("docs/still.md", "判断待ち: " + user + "\n")
        write("docs/later.md", "判断待ち: " + user + "\n")
        write("reports/old.md", "古い\n")
        base = commit("base")
        write(MANIFEST_PATH, (root / MANIFEST_PATH).read_text(encoding="utf-8") + f"private docs/h{base[:8]}.md\n")
        write(f"docs/h{base[:8]}.md", "x\n")
        write(MANIFEST_PATH, (root / MANIFEST_PATH).read_text(encoding="utf-8") + f"private docs/rev-{base[:8]}.md\n"
              "private " + wtf + "\nprivate docs/a(b).md\n"
              "public reports/資料\"控え.dat\n")
        write(f"docs/rev-{base[:8]}.md", "x\n")
        write(wtf, "x\n")
        write("docs/a(b).md", "x\n")
        h8 = base[:8]
        base = commit("base2")
        hfile = [p for p in tree_paths(root, base) if p.startswith("docs/h")][0]
        # 1. must pass
        write("reports/good.md", "結果は docs/pub.md の表と [表](../docs/pub.md)。置き場は ~/binbo-shogi-data/work/x。\n"
                                 "nn.bin の sha256 は " + "ab" * 32 + "。16 進 deadbeef0 はコミットでない。\n"
                                 "docs/allowed_priv.md は許す参照。reports/task*.md は glob なので見ない。\n")
        write("reports/night_x.md", "非公開: " + base + " と docs/priv.md と " + user + " と " + word + "\n")
        write("reports/task901.md", "判断待ち: " + base[:9] + "\n")
        write("reports/a.md", "[手順](docs/guide.md) は reports/docs/guide.md を指す\n")   # relative link: public
        write("docs/still.md", "判断待ち: " + user + "\n足した行\n")                       # pending stays unread
        good = commit("good")
        out, notes = check_range(root, base, good)
        if out or [n for n in notes if not n.startswith("未決 (pending)")]:
            bad.append(f"通るべき範囲で {len(out)} 件 / note {notes}: {out[:3]}")
        # 2. must be caught, one kind per line, and no value shown
        write("reports/bad.md", "\n".join([
            "流したのは " + base[:8] + " のコード。",                 # hash
            "docs/priv.md を見よ。docs/内規.mdを参照。",               # ref x2 (bare, a Japanese word after .md)
            "[手順](../docs/内規.md) と [手順2](../docs/%E7%B0%A1%E5%8D%98%20%E3%81%AA%E6%89%8B%E9%A0%86.md)",  # ref x2
            "置き場は " + user + "/data。", "鍵 " + key, "語 " + word + " の話", "記録 " + ptr,
            "[伏せる](../" + hfile + ") と [伏せる2](../" + mailf + ")",                       # ref x2, masked
            "[空白](<../docs/簡単 な手順.md>)",                                                        # ref x1
            "[rev](../docs/rev-" + h8 + ".md) [wt](../" + wtf + ")",  # ref x2 (+P5), masked
            "[括弧](../docs/a(b).md)",                                                               # ref x1
            "[定義]: ../docs/内規.md"]) + "\n")                                                    # ref x1
        write("reports/資料\"控え.dat", b"a\0b")                                                  # P7 with a quoted name
        write("R.md", "[手順](docs/guide.md)\n")                                                     # ref x1, not 2
        write("newtop.txt", "どこにも当たらない\n")
        write(word + ".txt", "x\n")                                 # unclassified, its name must be masked
        write("reports/blob.dat", b"a\0b")                          # P7
        write("reports/game.csa", "P1\n")                           # P6 (a game record by extension)
        badc = commit("bad")
        out, _ = check_range(root, good, badc)
        text = repr(out)
        want = ["hash", "lint", "ref", "unclassified"]
        if kinds(out) != want:
            bad.append(f"止まるべき範囲の種類 {kinds(out)} (期待 {want})")
        for rule in ("P1", "P2", "P3", "P5", "P6", "P7"):
            if not any(k == "lint" and w.startswith(rule) for k, _, w in out):
                bad.append(f"{rule} を拾わなかった")
        nref = sum(1 for k, _, _ in out if k == "ref")
        if nref != 12:
            bad.append(f"参照の指摘が {nref} 件 (期待 12: 裸 2, 相対 1, 符号化 1, 伏せる 4, 山かっこ 1, 括弧 1, "
                       "参照の定義 1, 根の文書 1)")
        if any(x in text for x in (base[:8], h8, "someone", word, key, ptr, "mail" + "@exam", "fixture123")):
            bad.append("見つけた値をそのまま出した")
        # 3. pathspec magic: tests/[ab].md (public) and tests/a.md (private) both change; only the public one is read
        write("tests/[ab].md", "公開 " + user + "\n")
        write("tests/a.md", "非公開 " + user + "\n")
        write("reports/late_nul.txt", "a" * 9000 + "\0")            # git: text (NUL after 8000 bytes)
        mag = commit("magic")
        out, _ = check_range(root, badc, mag)
        ats = sorted(at.split(":")[0] for k, at, _ in out if k == "lint" and not at.startswith("reports/late"))
        if ats != ["tests/[ab].md"]:
            bad.append(f"パスの記号: 公開側だけが 1 件のはずが {ats}")
        p7r = any("P7" in w for k, at, w in out if at.startswith("reports/late"))
        p7f = any("P7" in w for k, at, w in check_full(root, mag)[0] if at.startswith("reports/late"))
        if p7r != p7f:
            bad.append("NUL が後ろにあるファイルで range と full の P7 が食い違う")
        # 4. made public by the list only (its text unchanged): checked whole
        write(MANIFEST_PATH, (root / MANIFEST_PATH).read_text(encoding="utf-8").replace(
            "pending docs/later.md", "public docs/later.md"))
        write("docs/later.md", "判断待ち: " + user + "\n無害な 1 行\n")   # promoted and edited in one range
        prom = commit("promote")
        out, _ = check_range(root, mag, prom)
        if not any(k == "lint" and at.startswith("docs/later.md") for k, at, _ in out):
            bad.append("一覧だけで public にしたファイルを読まなかった")
        # 5. full: the same kinds, P6 and P7 included
        out, _ = check_full(root, prom)
        if not any(k == "lint" and "P7" in w and at.startswith("reports/資料") for k, at, w in out):
            bad.append("引用される名前のバイナリで full が P7 を出さない")
        if kinds(out) != want or not all(any(k == "lint" and w.startswith(r) for k, _, w in out)
                                            for r in ("P6", "P7")):
            bad.append(f"full の種類 {kinds(out)}")
        # 6. no list at the end: not checked, a note says so
        run("rm", "-q", MANIFEST_PATH)
        drop = commit("drop")
        out, notes = check_range(root, prom, drop)
        if out or not notes:
            bad.append("一覧の無い終点で note が出なかった")
    bad += growth_selftest()
    for b in bad:
        print(f"NG selftest: {b}")
    print(f"PUBLISH_SCOPE_SELFTEST {'FAIL' if bad else 'PASS'}")
    return 1 if bad else 0


def growth_selftest():
    """The notes on growth (new_pending): counted, with and without a reason, and never a finding."""
    bad = []
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)

        def commit(files):
            for rel, text in files.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text, encoding="utf-8")
            for c in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t" + "@" + "example.com", "commit", "-qm", "x"]):
                subprocess.run(["git", "-C", d, *c], check=True, capture_output=True)
            return subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

        subprocess.run(["git", "init", "-q", d], check=True)
        rules = "private tools/publish/**\npublic docs/a.md\n# why\npending docs/old.md\n"
        a = commit({MANIFEST_PATH: rules, "docs/a.md": "x\n", "docs/old.md": "x\n",
                    "tools/publish/ref_allow.txt": "#@keep\ndocs/kept.md\n#@later\ndocs/soon.md\n"})
        quiet = commit({"docs/a.md": "y\n"})
        more = "\npending docs/kept.md\npending docs/soon.md  # why\n# why\npending docs/c1.md\npending docs/c2.md\n"
        b = commit({MANIFEST_PATH: rules + more, "docs/kept.md": "x\n", "docs/soon.md": "x\n", "docs/c1.md": "x\n", "docs/c2.md": "x\n",
                    "docs/a.md": "y\n見る: docs/soon.md\n見る: docs/kept.md\n"})
        grown = lambda x, y: (lambda o, n: (o, [t for t in n if "P3" not in t]))(*check_range(root, x, y))  # noqa: E731
        if grown(a, quiet) != ([], []):
            bad.append(f"増えていない範囲で知らせが出た: {grown(a, quiet)}")
        want = ["未決 (pending) が増えた: 新しいファイル 4 本, 一覧の新しい行 4 行 (うち理由の無い行 1)",
                "「あとで public にする」の登録で通した新しい参照 1 か所"]
        if grown(quiet, b) != ([], want):
            bad.append(f"増えた範囲の知らせ: {grown(quiet, b)}")
    return bad


def main(argv):
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").strip()) if argv[:1] != ["selftest"] else None
    if argv[:1] == ["selftest"]:
        return selftest()
    if argv[:1] == ["range"] and len(argv) == 3:
        out, notes = check_range(root, argv[1], argv[2])
        report(out, notes)
        return 0
    if argv[:1] == ["full"] and len(argv) in (1, 2):
        out, notes = check_full(root, argv[1] if len(argv) == 2 else "HEAD")
        report(out, notes)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except BaseException as e:   # 値やパスは出さない
        print(f"PUBLISH_SCOPE_ERROR {type(e).__name__}")
        sys.exit(2)
