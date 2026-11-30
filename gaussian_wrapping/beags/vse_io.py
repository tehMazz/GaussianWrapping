"""Robust COLMAP scene loading for the VSE scripts (vse_s2.py, vse_s3.py).

Every Scene load runs scene/dataset_readers.readColmapSceneInfo, which REWRITES <dataset>/sparse/0/points3D.ply
(storePly, a plain truncate + write) and reads it back (fetchPly), and a bare `except: pass` turns any error into
"Could not find Colmap scene info". Two jobs that start together share the dataset dir, so one can read the other's
half-written PLY (job 65317674 died of it). robust_colmap_io() patches, only while it is active and only in this
process, dataset_readers' storePly / fetchPly / the "Colmap" loader:
  - storePly: skip the write when the PLY on disk is complete (readable, same vertex count, same xyz and rgb);
    otherwise write a temp file in the same directory and os.replace it (atomic: a reader sees the old or the new file,
    never a half one);
  - fetchPly: retry a failed read (another, unpatched process may be mid-write);
  - the Colmap loader: retry on its catch-all ValueError.
The content written is the same as storePly's, so other pipelines (train.py etc., which never enter the context) are
unchanged; after the context exits the original functions are back.
"""
import os
import socket
import time
from contextlib import contextmanager

import numpy as np


def _log(msg):
    print(f"[vse_io] {msg}", flush=True)


def ply_matches(path, xyz, rgb):
    """True when `path` is a complete PLY with exactly these vertices (xyz float32, rgb uint8); False on any error."""
    try:
        from plyfile import PlyData
        v = PlyData.read(path)["vertex"]
        if v.count != len(xyz):
            return False
        pos = np.stack([v["x"], v["y"], v["z"]], 1)
        col = np.stack([v["red"], v["green"], v["blue"]], 1)
        return bool(np.array_equal(pos, np.asarray(xyz, dtype=np.float32)) and
                    np.array_equal(col, np.asarray(rgb).astype(np.uint8)))
    except Exception:
        return False


def store_ply_safe(path, xyz, rgb, store=None):
    """storePly without the race: skip when the file already holds these points, else temp file + os.replace.
    store: the writer (default dataset_readers' original storePly). Returns "skipped" | "written"."""
    if store is None:
        from scene.dataset_readers import storePly as store
    if os.path.exists(path) and ply_matches(path, xyz, rgb):
        return "skipped"
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"     # unique across the nodes sharing the dataset dir
    try:
        store(tmp, xyz, rgb)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return "written"


def with_retry(fn, retries=5, wait_s=3.0, what="call", exc=Exception, sleep=time.sleep):
    """fn() retried up to `retries` extra times on `exc`, waiting wait_s between tries (the last error is raised)."""
    for i in range(retries + 1):
        try:
            return fn()
        except exc as e:
            if i == retries:
                raise
            _log(f"{what} failed ({type(e).__name__}: {e}); retry {i + 1}/{retries} in {wait_s:.0f} s")
            sleep(wait_s)


@contextmanager
def robust_colmap_io(retries=5, wait_s=3.0, sleep=time.sleep):
    """Patch scene.dataset_readers for the duration of the block (see the module docstring)."""
    import scene.dataset_readers as dr
    store0, fetch0, colmap0 = dr.storePly, dr.fetchPly, dr.sceneLoadTypeCallbacks["Colmap"]

    def store(path, xyz, rgb):
        r = store_ply_safe(path, xyz, rgb, store0)
        _log(f"{path}: {r}")

    def fetch(path):
        return with_retry(lambda: fetch0(path), retries, wait_s, f"read {path}", sleep=sleep)

    def colmap(*args, **kw):
        return with_retry(lambda: colmap0(*args, **kw), retries, wait_s, "Colmap scene load", ValueError, sleep=sleep)

    dr.storePly, dr.fetchPly, dr.sceneLoadTypeCallbacks["Colmap"] = store, fetch, colmap
    try:
        yield
    finally:
        dr.storePly, dr.fetchPly, dr.sceneLoadTypeCallbacks["Colmap"] = store0, fetch0, colmap0
