"""Download many files from the Modal volume in one process (one login, parallel reads).

`modal volume get` per file costs ~5-8 s of startup each; this does 60 files in seconds.
Reading a volume does not start a container, so it costs nothing.

usage: python vol_fetch.py <list.txt with one volume path per line> <dest dir>
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import modal

vol = modal.Volume.from_name("xray-hazard-vol")


def fetch(path, dest):
    out = os.path.join(dest, os.path.basename(path))
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return "skip"
    with open(out, "wb") as f:
        for chunk in vol.read_file(path):
            f.write(chunk)
    return "ok"


if __name__ == "__main__":
    paths = [l.strip() for l in open(sys.argv[1]) if l.strip()]  # strip() also drops Windows \r
    os.makedirs(sys.argv[2], exist_ok=True)
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda p: fetch(p, sys.argv[2]), paths))
    print({r: res.count(r) for r in set(res)}, "->", sys.argv[2])
