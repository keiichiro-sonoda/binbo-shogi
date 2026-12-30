#!/usr/bin/env python3
"""Fetch public floodgate game records (CSA) for a range of days.

    python3 -I experiments/book/fetch_floodgate.py --out ~/binbo-shogi-data/public/floodgate_csa 20261111 20261120

One connection, one request at a time with a pause (--pause, default 0.2 s). Only floodgate-300-10F games. Files whose
name contains this project's engine name are skipped (the request URL must not carry it; we have those games locally).
Finished files are skipped on a rerun. The records are untrusted text: read them with python -I, never execute them.
Prints FG_FETCH lines and ends with FG_FETCH_DONE.
"""
import argparse
import datetime
import http.client
import os
import re
import time
import urllib.parse

HOST, BASE = "wdoor.c.u-tokyo.ac.jp", "/shogi/x"
SKIP = "binbo"


def get(conn, path):
    for attempt in range(4):
        try:
            conn[0].request("GET", path, headers={"User-Agent": "curl", "Connection": "keep-alive"})
            r = conn[0].getresponse()
            body = r.read()
            return r.status, body
        except (http.client.HTTPException, OSError):
            time.sleep(5 * (attempt + 1))
            conn[0] = http.client.HTTPSConnection(HOST, timeout=60)
    return 0, b""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first")
    ap.add_argument("last")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pause", type=float, default=0.2)
    a = ap.parse_args()
    d0 = datetime.datetime.strptime(a.first, "%Y%m%d").date()
    d1 = datetime.datetime.strptime(a.last, "%Y%m%d").date()
    conn = [http.client.HTTPSConnection(HOST, timeout=60)]
    total = got = failed = 0
    day = d0
    while day <= d1:
        ddir = os.path.join(os.path.expanduser(a.out), day.strftime("%Y%m%d"))
        os.makedirs(ddir, exist_ok=True)
        status, body = get(conn, f"{BASE}/{day:%Y/%m/%d}/")
        names = sorted(set(re.findall(r'href="([^"/]+\.csa)"', body.decode("utf-8", "replace")))) if status == 200 else []
        names = [n for n in names if "floodgate-300-10F" in n and SKIP not in n.lower()
                 and re.fullmatch(r"[A-Za-z0-9+_.\-]+", n)]
        new = 0
        for n in names:
            total += 1
            dst = os.path.join(ddir, n)
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                continue
            status, body = get(conn, f"{BASE}/{day:%Y/%m/%d}/{urllib.parse.quote(n)}")
            if status == 200 and body:
                with open(dst + ".part", "wb") as f:
                    f.write(body)
                os.replace(dst + ".part", dst)
                got += 1
                new += 1
            else:
                failed += 1
            time.sleep(a.pause)
        print(f"FG_FETCH {day:%Y%m%d} listed={len(names)} new={new} failed_total={failed} {time.strftime('%F %T')}", flush=True)
        day += datetime.timedelta(days=1)
    print(f"FG_FETCH_DONE files={total} fetched={got} failed={failed} {time.strftime('%F %T')}", flush=True)


if __name__ == "__main__":
    main()
