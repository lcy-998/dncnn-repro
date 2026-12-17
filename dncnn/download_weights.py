"""Fetch the official MatConvNet ``.mat`` weights via the GitHub API.

Why not `git clone` / release assets?
  * The KAIR release assets redirect to release-assets.githubusercontent.com,
    which is blocked in some networks.
  * A sparse checkout of the whole ``model/`` tree pulls ~30 MB of unrelated
    sigma=10..75 files and needs a working git index.

The API blob endpoint returns one file at a time as base64 and works wherever
api.github.com is reachable.

Usage:
    uv run python -m dncnn.download_weights --out .cache/mat
"""

import argparse
import base64
import json
import urllib.request
from pathlib import Path

WANTED = {
    "model/specifics/sigma=15.mat": "sigma_15",
    "model/specifics/sigma=25.mat": "sigma_25",
    "model/specifics/sigma=50.mat": "sigma_50",
    "model/GD_Gray_Blind.mat": "blind",
}


def _get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "dncnn-repro"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def fetch(out_dir=".cache/mat", repo="cszn/DnCNN", branch="master"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tree = _get_json(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
    shas = {x["path"]: x["sha"] for x in tree["tree"] if x["path"] in WANTED}

    missing = sorted(set(WANTED) - set(shas))
    if missing:
        raise SystemExit(f"not found in repo: {missing}")

    paths = []
    for path, sha in shas.items():
        dest = out / Path(path).name
        blob = _get_json(f"https://api.github.com/repos/{repo}/git/blobs/{sha}")
        dest.write_bytes(base64.b64decode(blob["content"]))
        print(f"{dest}  {dest.stat().st_size/1e6:.2f} MB")
        paths.append(dest)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".cache/mat")
    args = ap.parse_args()
    fetch(args.out)


if __name__ == "__main__":
    main()
