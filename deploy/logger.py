"""Chunked NPZ logger. Low-level state at its native rate, control records at 50 Hz.

A run directory holds ``meta.json``, ``low_XXXX.npz`` chunks (every lowstate),
``ctl_XXXX.npz`` chunks (every policy step) and ``events.json``. Chunks are
written every ``chunk_s`` seconds from a background thread, so a crash loses at
most one chunk and the control loop never waits on the disk.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np


class ChunkLogger:
    def __init__(self, root: str | Path, meta: dict, chunk_s: float = 10.0):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = Path(root) / f"{stamp}_{meta.get('tag', 'run')}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        self.chunk_s = chunk_s
        self._buf = {"low": [], "ctl": []}
        self._idx = {"low": 0, "ctl": 0}
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self._q: queue.Queue = queue.Queue()
        self._w = threading.Thread(target=self._writer, daemon=True)
        self._w.start()
        self.counts = {"low": 0, "ctl": 0}

    def low(self, st) -> None:
        rec = {"t": st.t, "q": st.q, "dq": st.dq, "tau_est": st.tau_est, "temp": st.temp,
               "quat": st.quat, "gyro": st.gyro, "acc": st.acc, "keys": st.keys, "stick": st.stick}
        if st.truth:
            rec.update({f"truth_{k}": v for k, v in st.truth.items()})
        self._add("low", rec)

    def ctl(self, rec: dict) -> None:
        self._add("ctl", rec)

    def _add(self, kind, rec) -> None:
        with self._lock:
            self._buf[kind].append(rec)
            self.counts[kind] += 1
            if time.perf_counter() - self._t0 > self.chunk_s:
                self._flush_locked()

    def _flush_locked(self) -> None:
        for kind in ("low", "ctl"):
            if self._buf[kind]:
                self._q.put((kind, self._idx[kind], self._buf[kind]))
                self._idx[kind] += 1
                self._buf[kind] = []
        self._t0 = time.perf_counter()

    def _writer(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            kind, idx, recs = item
            keys = recs[0].keys()
            arrs = {}
            for k in keys:
                try:
                    arrs[k] = np.asarray([r[k] for r in recs])
                except Exception:
                    arrs[k] = np.asarray([str(r[k]) for r in recs])
            np.savez_compressed(self.dir / f"{kind}_{idx:04d}.npz", **arrs)

    def close(self, events: list | None = None) -> Path:
        with self._lock:
            self._flush_locked()
        self._q.put(None)
        self._w.join(timeout=30)
        (self.dir / "events.json").write_text(json.dumps(events or [], indent=1, default=str))
        return self.dir


def load_run(run_dir: str | Path) -> tuple[dict, dict, dict]:
    """Concatenate a run's chunks back into arrays."""
    run_dir = Path(run_dir)
    out = {}
    for kind in ("low", "ctl"):
        files = sorted(run_dir.glob(f"{kind}_*.npz"))
        parts = [dict(np.load(f, allow_pickle=False)) for f in files]
        out[kind] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}
    return json.loads((run_dir / "meta.json").read_text()), out["low"], out["ctl"]
