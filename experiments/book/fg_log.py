#!/usr/bin/env python3
"""floodgate のログ (usi-csa-bridge の出力) を対局ごとに読む。coverage_games.py が使う。

読むのは手番・結果・指し手・評価値・時間だけで, 対局者の名前は読まない。
秘密の行 (trip, password, login など) は読む前に捨て, 行そのものはどこにも出さない。
局面は CSA の指し手を平手の初期局面から並べ直して作る。
"""
import re

import cshogi

MIN_OWN_MOVES = 10  # これより短い対局 (相手がすぐ投了したなど) は数に入れない

SECRET = re.compile(r"trip|password|passwd|secret|login", re.I)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
LINE = re.compile(r"^\[(\S+)\] \[\w+\] (csa|usi) - sid=\d+: ([<>]) (.*)$")
RUN = re.compile(r"fg_(t\d+)_(\d{8}-\d{6})\.log$")
CSA_MOVE = re.compile(r"^([+-])(\d{4}[A-Z]{2})(?:,(.*))?$")
CSA_COMMENT = re.compile(r"^'\* (-?\d+)")
INFO_SCORE = re.compile(r"\bscore (cp|mate) (-?\d+)( lowerbound| upperbound)?")
INFO_DEPTH = re.compile(r"\bdepth (\d+)")
INFO_NODES = re.compile(r"\bnodes (\d+)")
INFO_PV = re.compile(r"\bpv (.*)$")
GO = re.compile(r"^go (ponder )?btime (\d+) wtime (\d+)")
POSITION = re.compile(r"^position (startpos|sfen .*?)(?: moves (.*))?$")


def read_games(path):
    """ログを対局ごとに切る。秘密の行は捨てる。返すのは (向き, 中身) の列の列。"""
    games, cur = [], None
    with open(path, errors="replace") as f:
        for raw in f:
            if SECRET.search(raw):
                continue
            m = LINE.match(ANSI.sub("", raw.rstrip("\n")))
            if not m:
                continue
            chan, arrow, body = m.group(2), m.group(3), m.group(4)
            if chan == "csa" and arrow == "<" and body.startswith("Game_ID:"):
                cur = {"id": body[len("Game_ID:"):], "lines": []}
                games.append(cur)
            elif cur is not None:
                cur["lines"].append((chan, arrow, body))
    return games


def parse_game(g):
    side, marks = None, []
    moves = []          # 確定した指し手 (符号, CSA) を順に
    own = []            # 自分の指し手: dict
    positions = set()   # bridge が渡した position の手の並び
    nonstd_start = False
    info, clock, pending = None, None, None
    for chan, arrow, body in g["lines"]:
        if chan == "usi":
            if arrow == "<" and body.startswith("info "):
                s = INFO_SCORE.search(body)
                if s:
                    d, n, pv = INFO_DEPTH.search(body), INFO_NODES.search(body), INFO_PV.search(body)
                    info = {"kind": s.group(1), "val": int(s.group(2)), "bound": (s.group(3) or "").strip(),
                            "depth": int(d.group(1)) if d else None, "nodes": int(n.group(1)) if n else None,
                            "pv": pv.group(1).split() if pv else []}
            elif arrow == ">":
                p = POSITION.match(body)
                if p:
                    if p.group(1) != "startpos":
                        nonstd_start = True
                    positions.add(tuple((p.group(2) or "").split()))
                    continue
                q = GO.match(body)
                if q:
                    clock = (int(q.group(2)), int(q.group(3)))
                    if not q.group(1):   # 先読みでない go: ここから新しい探索。前の探索の値は持ち越さない
                        info = None
            continue
        # csa
        if arrow == "<":
            if body.startswith("Your_Turn:"):
                side = body[-1]
            elif body.startswith("#") or body.startswith("%"):
                marks.append(body.split(",")[0])
            else:
                m = CSA_MOVE.match(body)
                if m:
                    moves.append((m.group(1), m.group(2)))
                    if m.group(1) == side and pending is not None and pending["csa"] == m.group(2):
                        t = re.match(r"T(\d+)", m.group(3) or "")
                        pending["ply"] = len(moves)
                        pending["used"] = int(t.group(1)) if t else None
                        own.append(pending)
                    pending = None
        else:
            m = CSA_MOVE.match(body)
            if m:
                c = CSA_COMMENT.match(m.group(3) or "")
                mine = None if clock is None else clock[0 if m.group(1) == "+" else 1]
                pending = {"csa": m.group(2), "info": info, "left_ms": mine,
                           "comment": int(c.group(1)) if c else None}
                info = None
            elif body.startswith("%"):
                marks.append(body.split(",")[0])
    result = "W" if "#WIN" in marks else "L" if "#LOSE" in marks else "D" if "#DRAW" in marks else "?"
    return {"side": side, "result": result, "marks": marks, "moves": moves, "own": own,
            "positions": positions, "nonstd_start": nonstd_start}


def replay(game):
    """CSA の手を初期局面から並べる。返すのは (手番前の sfen の列, USI の手の列)。非合法なら None。"""
    b = cshogi.Board()
    sfens, usis = [], []
    for sign, csa in game["moves"]:
        if (sign == "+") != (b.turn == cshogi.BLACK):
            return None
        mv = b.move_from_csa(csa)
        if not mv or not b.is_legal(mv):
            return None
        sfens.append(b.sfen())
        usis.append(cshogi.move_to_usi(mv))
        b.push(mv)
    return sfens, usis
