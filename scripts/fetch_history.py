"""Download the non-padded part of each player's history from the DraftRec share.

Only players whose history has >= --min-games games are fetched, and only their
real rows (not the zero padding), so ~0.9 GB covers ~95% of all player-games.
Output: data/raw/hist_chunks/chunk_XXXX.npz, each holding
  users (k,) int32, lengths (k,) int32, rows (sum(lengths), 57) float32.
Rerunning resumes: chunks that already exist are skipped.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tilt.matches import load_player_games  # noqa: E402
from tilt.remote import RemoteHistory  # noqa: E402

OUT = ROOT / "data/raw/hist_chunks"
EXTRA_ROWS = 3  # histories can run 1-2 rows past the last CSV-listed index


def fetch_user(rh: RemoteHistory, user: int, n_rows: int) -> tuple[int, np.ndarray, int]:
    """Real rows of ``user`` plus the number of bytes downloaded."""
    a = rh.user_rows(user, n_rows)
    nbytes = a.nbytes
    pad = np.nonzero(a[:, 0] == 0)[0]  # champion PAD == 0 marks the end of history
    while len(pad) == 0 and len(a) < rh.max_hist:
        # history runs past our guess: extend in steps rather than pulling the whole block
        more = min(max(len(a), 16), rh.max_hist - len(a))
        start = rh.data_offset + user * rh.user_bytes + len(a) * rh.row_bytes
        raw = rh.get_range(start, start + more * rh.row_bytes - 1)
        b = np.frombuffer(raw, dtype="<f4").reshape(more, rh.n_feat)
        nbytes += b.nbytes
        a = np.concatenate([a, b])
        pad = np.nonzero(a[:, 0] == 0)[0]
    end = pad[0] if len(pad) else len(a)
    return user, a[:end].copy(), nbytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-games", type=int, default=20)
    ap.add_argument("--budget-gb", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--max-games", type=int, default=None, help="only players with fewer games than this")
    ap.add_argument("--prefix", default="chunk", help="output file prefix (use a new one for a new batch)")
    ap.add_argument("--hard-cap-gb", type=float, default=1.5, help="abort if downloaded bytes exceed this")
    args = ap.parse_args()

    pg = load_player_games()
    span = pg.groupby("user").hidx.max() + 1
    have = [np.load(p)["users"] for p in sorted(OUT.glob("*.npz")) if ".tmp" not in p.name]
    have = np.concatenate(have) if have else np.array([], dtype=np.int32)
    users = span[(span >= args.min_games) & ~span.index.isin(have)]
    if args.max_games is not None:
        users = users[users < args.max_games]
    users = users.sort_index()
    if users.empty:
        print("nothing to fetch")
        return
    est = ((users + EXTRA_ROWS).clip(upper=1145) * 57 * 4).cumsum()
    users = users[est <= args.budget_gb * 1e9]
    print(f"{len(users)} users, est {est.iloc[len(users) - 1] / 1e9:.3f} GB", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    rh = RemoteHistory()
    uids = users.index.to_numpy()
    n_chunks = (len(uids) + args.chunk - 1) // args.chunk
    t0 = time.time()
    on_disk = sum(p.stat().st_size for p in OUT.glob("*.npz"))
    downloaded = 0
    for ci in range(n_chunks):
        path = OUT / f"{args.prefix}_{ci:04d}.npz"
        if path.exists():
            continue
        cu = uids[ci * args.chunk : (ci + 1) * args.chunk]
        res: dict[int, np.ndarray] = {}
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [
                ex.submit(fetch_user, rh, int(u), min(int(users[u]) + EXTRA_ROWS, 1145)) for u in cu
            ]
            for f in as_completed(futs):
                u, a, nb = f.result()
                res[u] = a
                downloaded += nb
        if (on_disk + downloaded) / 1e9 > args.hard_cap_gb:
            raise SystemExit(f"hard cap hit: {(on_disk + downloaded) / 1e9:.3f} GB")
        order = sorted(res)
        lengths = np.array([len(res[u]) for u in order], dtype=np.int32)
        rows = np.concatenate([res[u] for u in order]).astype(np.float32)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, users=np.array(order, dtype=np.int32), lengths=lengths, rows=rows)
        tmp.rename(path)
        el = time.time() - t0
        print(
            f"chunk {ci + 1}/{n_chunks} done, {lengths.sum()} rows, "
            f"{downloaded / 1e6:.1f} MB this run, elapsed {el / 60:.1f} min",
            flush=True,
        )


if __name__ == "__main__":
    main()
