"""Byte-range access to the DraftRec ``user_history.npy`` on its public Synology share.

The file is a C-ordered float32 array of shape (n_users, max_hist, n_feat) =
(62466, 1145, 57) behind a 128-byte .npy header. Each user's history is therefore
one contiguous block, and their real games occupy the start of that block (the
rest is zero padding), so we can fetch only the rows we need.
"""
from __future__ import annotations

import ast
import json
import time

import numpy as np
import requests

SHARE_URL = (
    "https://davian-lab.tw2.quickconnect.to/d/s/"
    "o9mpSh3FqCKvOVvkEO5NauhID5OGhRc7/uyXjCG-PHwyJv17OSlAsZSUIzTjg50xt-tbBgS4dDbAk"
)
PERMANENT_LINK = "o9mpSh3FqCKvOVvkEO5NauhID5OGhRc7"
FILE_ID = "678991348864432057"
FILE_SIZE = 16_307_374_088


class RemoteHistory:
    def __init__(self, timeout: float = 120.0):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "Mozilla/5.0 (research data client)"
        r = self.session.get(SHARE_URL, timeout=timeout)
        r.raise_for_status()
        self.base = r.url.split("/d/s/")[0]
        token = next(
            (c.value for c in self.session.cookies if c.name.startswith("drive-sharing-")), None
        )
        if token is None:
            raise RuntimeError("Share page did not issue a sharing cookie")
        self.url = f"{self.base}/d/s/{PERMANENT_LINK}/webapi/entry.cgi/user_history.npy"
        self.params = {
            "api": "SYNO.SynologyDrive.Files",
            "method": "download",
            "version": "2",
            "files": json.dumps([f"id:{FILE_ID}"]),
            "force_download": "true",
            "json_error": "true",
            "sharing_token": json.dumps(token),
        }
        self._read_header()

    def get_range(self, start: int, end_inclusive: int, retries: int = 5) -> bytes:
        want = end_inclusive - start + 1
        for attempt in range(retries):
            try:
                r = self.session.get(
                    self.url,
                    params=self.params,
                    headers={"Range": f"bytes={start}-{end_inclusive}"},
                    timeout=self.timeout,
                )
                if r.status_code == 206 and len(r.content) == want:
                    return r.content
                err = f"status={r.status_code} len={len(r.content)} want={want}"
            except requests.RequestException as e:  # network hiccup through the relay
                err = repr(e)
            time.sleep(2**attempt)
        raise RuntimeError(f"range {start}-{end_inclusive} failed: {err}")

    def _read_header(self) -> None:
        raw = self.get_range(0, 127)
        assert raw[:6] == b"\x93NUMPY", "not an .npy file"
        major = raw[6]
        hlen = int.from_bytes(raw[8:10], "little") if major == 1 else int.from_bytes(raw[8:12], "little")
        off = 10 if major == 1 else 12
        # literal_eval parses the dict literal without executing code (no pickle involved)
        hdr = ast.literal_eval(raw[off : off + hlen].decode("latin1"))
        assert hdr["descr"] == "<f4" and not hdr["fortran_order"]
        self.data_offset = off + hlen
        self.shape = tuple(hdr["shape"])
        self.n_users, self.max_hist, self.n_feat = self.shape
        self.row_bytes = self.n_feat * 4
        self.user_bytes = self.max_hist * self.row_bytes
        assert self.data_offset + self.n_users * self.user_bytes == FILE_SIZE

    def user_rows(self, user: int, n_rows: int) -> np.ndarray:
        """First ``n_rows`` history rows of ``user`` as a (n_rows, n_feat) float32 array."""
        n_rows = min(n_rows, self.max_hist)
        start = self.data_offset + user * self.user_bytes
        raw = self.get_range(start, start + n_rows * self.row_bytes - 1)
        return np.frombuffer(raw, dtype="<f4").reshape(n_rows, self.n_feat)
