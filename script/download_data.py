#!/usr/bin/env python3
"""Download the DraftRec League of Legends data into ./data (Python 3.9+)."""

import argparse
import ast
import csv
import http.client
import json
import math
from pathlib import Path
import shutil
import struct
import sys
from urllib.request import Request, urlopen

import tqdm


REPO_DATA = "https://raw.githubusercontent.com/dojeon-ai/DraftRec/master/data/lol/"
HISTORY_URL = (
    "https://davian-lab.quickconnect.to/d/s/o9mpSh3FqCKvOVvkEO5NauhID5OGhRc7/"
    "uyXjCG-PHwyJv17OSlAsZSUIzTjg50xt-tbBgS4dDbAk"
)
REPO_FILES = (
    "train.csv", "val.csv", "test.csv", "feature_to_array_idx.json",
    "categorical_ids.json", "RIOT_API_info.json", "train_champion_role_ratio.json",
    "train_champion_win_rate.json",
)
HISTORY_NAME = "user_history.npy"
HISTORY_SHAPE = (62_466, 1_145, 57)
CHUNK = 4 * 1024 * 1024


def validate_history(path):
    """Check the NPY header and file length without loading the array."""
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8 or not prefix.startswith(b"\x93NUMPY"):
            raise ValueError("Expected a NumPy .npy file, not a web page or archive")
        version = tuple(prefix[6:])
        if version not in ((1, 0), (2, 0), (3, 0)):
            raise ValueError(f"Unsupported NumPy file version {version}")
        fmt = "<H" if version == (1, 0) else "<I"
        length, = struct.unpack(fmt, stream.read(struct.calcsize(fmt)))
        if not 0 < length <= 10_000:
            raise ValueError("Unexpected NumPy header length")
        encoding = "utf-8" if version == (3, 0) else "latin-1"
        header = ast.literal_eval(stream.read(length).decode(encoding).strip())
        if not isinstance(header, dict):
            raise ValueError("Invalid NumPy header")
        if header.get("shape") != HISTORY_SHAPE or header.get("descr") not in ("<f4", ">f4"):
            raise ValueError(f"Expected float32 with shape {HISTORY_SHAPE}")
        expected = stream.tell() + math.prod(HISTORY_SHAPE) * 4
    if path.stat().st_size != expected:
        raise ValueError(f"Incorrect file size (expected {expected:,} bytes)")


def validate(path, name):
    if name == HISTORY_NAME:
        validate_history(path)
    elif name.endswith(".csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            columns = next(reader, [])
            if not {f"User{i}" for i in range(1, 11)}.issubset(columns) or not next(reader, []):
                raise ValueError("Missing DraftRec columns or match rows")
    elif name.endswith((".json", ".ipynb")):
        with path.open(encoding="utf-8") as stream:
            obj = json.load(stream)
        if not isinstance(obj, dict) or (name.endswith(".ipynb") and "cells" not in obj):
            raise ValueError("Unexpected JSON structure")
    elif not path.is_file() or path.stat().st_size == 0:
        raise ValueError("Empty download")


def install(destination, *, url=None, local=None):
    name = destination.name
    if destination.exists():
        validate(destination, name)
        print(f"Already present: {destination}", flush=True)
        return

    partial = destination.with_name(name + ".part")
    print(f"{'Copying' if local else 'Downloading'} {name} ...", flush=True)
    try:
        if local is not None:
            validate(local, name)
            shutil.copyfile(local, partial)
        else:
            request = Request(url, headers={"User-Agent": "DraftRec-data-downloader/1.0"})
            with urlopen(request, timeout=45) as source:
                if source.headers.get_content_type() in ("text/html", "application/xhtml+xml"):
                    raise ValueError("The source returned a web page instead of a file")
                first = source.read(8)
                if name == HISTORY_NAME and not first.startswith(b"\x93NUMPY"):
                    raise ValueError("The source did not return a direct .npy download")
                count = len(first)
                reported_length = source.headers.get("Content-Length")
                total = int(reported_length) if reported_length is not None else None
                with partial.open("wb") as output, tqdm.tqdm(
                    total=total, desc=name, unit="B", unit_scale=True, unit_divisor=1024
                ) as progress:
                    output.write(first)
                    progress.update(count)
                    while True:
                        chunk = source.read(CHUNK)
                        if not chunk:
                            break
                        output.write(chunk)
                        count += len(chunk)
                        progress.update(len(chunk))
                if total is not None and count != total:
                    raise ValueError(f"Incomplete transfer ({count:,} bytes received)")
        validate(partial, name)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Saved: {destination}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="destination (default: ./data)")
    history = parser.add_mutually_exclusive_group()
    history.add_argument("--history-file", type=Path, help="copy an existing or browser-downloaded .npy")
    history.add_argument("--history-url", help="override the public share with a direct .npy download URL")
    history.add_argument("--metadata-only", action="store_true", help="download only the files hosted on GitHub")
    args = parser.parse_args(argv)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    tasks = [(name, {"url": REPO_DATA + name}) for name in REPO_FILES]
    if not args.metadata_only:
        source = {"local": args.history_file} if args.history_file else {"url": args.history_url or HISTORY_URL}
        tasks.append((HISTORY_NAME, source))
    for name, source in tasks:
        dest = args.data_dir / name
        try:
            install(dest, **source)
        except (OSError, ValueError, SyntaxError, struct.error, http.client.HTTPException) as exc:
            failures.append(name)
            print(f"Could not install {dest}: {exc}", file=sys.stderr)
            if dest.exists():
                print("The existing file was left in place. Move it aside if it is invalid, then retry.", file=sys.stderr)
            elif name == HISTORY_NAME and not args.history_file:
                print(f"Open the authors' share in your browser: {HISTORY_URL}\n"
                      "If it downloads an archive, extract user_history.npy first. Then rerun with\n"
                      '  python download_draftrec.py --history-file "PATH_TO/user_history.npy"\n'
                      "Use the same --data-dir if you changed it.", file=sys.stderr)
    if failures:
        print("Not installed: " + ", ".join(failures), file=sys.stderr)
        return 1
    print(f"DraftRec files are ready in {args.data_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
