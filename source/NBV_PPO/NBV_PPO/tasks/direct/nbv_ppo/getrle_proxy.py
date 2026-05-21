#!/usr/bin/env python3
"""
GetRLE proxy — runs as system Python 3.12 with the semantic octree workspace sourced.

Isaac Lab spawns this as a subprocess (Popen) with a modified environment that
includes the workspace lib directory in LD_LIBRARY_PATH. Communication over
stdin/stdout uses a binary protocol so no Python ABI issues arise between
the Isaac Lab Kit Python 3.11 and this system Python 3.12 process.

Binary protocol (big-endian):
  RX per batch:
    4B uint32  num_envs
    num_envs × ((3 + NUM_CANDIDATES×3) × 4B float32):
        [origin_x, origin_y, origin_z,  ← 3 floats
         c0x, c0y, c0z, ..., cNx, cNy, cNz]  ← NUM_CANDIDATES×3 floats

  TX per batch:
    num_envs × (NUM_CANDIDATES × NUM_CHANNELS × 4B float32):
        semantic histogram per candidate, flattened
        channel order: [cls0_prob, cls1_prob, ..., cls5_prob, others_prob]

Exits cleanly when stdin closes (EOF).
"""
import sys
import os
import struct
import time

# Strip Isaac Lab / Kit paths before any numpy import to avoid loading
# the Python 3.11 numpy C extensions into this Python 3.12 process.
_ISAACLAB_MARKERS = ("IsaacLab", "_isaac_sim", "omni.kit", "pip_prebundle", "extscache")
sys.path = [p for p in sys.path if not any(m in p for m in _ISAACLAB_MARKERS)]

import numpy as np

# --- workspace paths (must match colcon install layout) ---
_WS_LIB  = ("/home/fondecyt/workspaces/octree/active-vision/install"
             "/semantic_octomap_interfaces/lib")
_WS_SITE = _WS_LIB + "/python3.12/site-packages"

if _WS_SITE not in sys.path:
    sys.path.insert(0, _WS_SITE)

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from semantic_octomap_interfaces.srv import GetRLE  # noqa: E402

NUM_CANDIDATES  = 360
NUM_CHANNELS    = 7    # 6 semantic classes + others
SERVICE_TIMEOUT = 0.3  # seconds per env (generous to absorb executor contention)
WAIT_FOR_SERVICE_SEC = 30.0  # max time to wait for /semantic_octomap/query_rle


def _rle_list_to_histograms(rle_entries, num_envs: int) -> np.ndarray:
    """
    Convert a flat list of RayRLE messages (one per (env,candidate)) into
    a (num_envs, NUM_CANDIDATES, NUM_CHANNELS) array.

    The C++ service returns rle_list with exactly len(end_points) entries,
    so we know each block of NUM_CANDIDATES belongs to one env.
    """
    hist = np.zeros((num_envs, NUM_CANDIDATES, NUM_CHANNELS), dtype=np.float32)
    for idx, ray_rle in enumerate(rle_entries):
        env_idx  = idx // NUM_CANDIDATES
        cand_idx = idx %  NUM_CANDIDATES
        if env_idx >= num_envs:
            break
        total_len = 0.0
        h = np.zeros(NUM_CHANNELS, dtype=np.float32)
        for le in ray_rle.le_list:
            if len(le.le) < NUM_CHANNELS + 1:
                continue
            run_len   = float(le.le[0])
            logodds   = np.asarray(le.le[1: NUM_CHANNELS + 1], dtype=np.float32)
            exp_lo    = np.exp(np.clip(logodds, -10.0, 10.0))
            probs     = exp_lo / (1.0 + exp_lo.sum())
            h        += run_len * probs
            total_len += run_len
        if total_len > 0:
            h /= total_len
        hist[env_idx, cand_idx] = h
    return hist


class GetRLEProxy(Node):
    def __init__(self):
        super().__init__('getrle_proxy')
        self._client = self.create_client(GetRLE, '/semantic_octomap/query_rle')

        # Block until the service is available so the very first batch is not
        # silently lost. We log once a second so the parent process can see
        # what we are waiting on.
        waited = 0.0
        while not self._client.wait_for_service(timeout_sec=1.0):
            waited += 1.0
            sys.stderr.write(
                f"[getrle-proxy] waiting for /semantic_octomap/query_rle "
                f"({waited:.0f}s)\n"
            )
            sys.stderr.flush()
            if waited >= WAIT_FOR_SERVICE_SEC:
                sys.stderr.write(
                    "[getrle-proxy] service not available after "
                    f"{WAIT_FOR_SERVICE_SEC:.0f}s — proceeding anyway\n"
                )
                sys.stderr.flush()
                break

    def query_batch(self, data: np.ndarray) -> np.ndarray:
        """
        data: (num_envs, 303) float32 — per env: 3 origin + 300 candidates flat.

        Sequential one-call-per-env. We tried firing all futures in parallel
        but the C++ side runs a SingleThreadedExecutor + mutex around the
        octree, so the server processes them serially anyway, and the async
        overhead makes total wall-time worse (~250 ms vs ~100 ms sequential).
        """
        num_envs = data.shape[0]
        out = np.zeros((num_envs, NUM_CANDIDATES * NUM_CHANNELS), dtype=np.float32)

        for e in range(num_envs):
            req = GetRLE.Request()
            req.origin = Point(x=float(data[e, 0]),
                               y=float(data[e, 1]),
                               z=float(data[e, 2]))
            cands = data[e, 3:].reshape(NUM_CANDIDATES, 3)
            req.end_points = [
                Point(x=float(c[0]), y=float(c[1]), z=float(c[2]))
                for c in cands
            ]

            future = self._client.call_async(req)
            deadline = time.monotonic() + SERVICE_TIMEOUT
            while not future.done() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.01)

            if future.done() and future.result() is not None:
                hist = _rle_list_to_histograms(
                    future.result().rle_list, num_envs=1
                )  # (1, 100, 7)
                out[e] = hist[0].flatten()
            else:
                # Cancel + remove from pending so the client state stays clean
                # across batches (otherwise leaks cause future calls to hang).
                future.cancel()
                try:
                    self._client.remove_pending_request(future)
                except Exception:
                    pass

        return out


def _recv_exact(stream, nbytes: int) -> bytes:
    buf = b''
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError("stdin closed")
        buf += chunk
    return buf


def main():
    rclpy.init()
    node = GetRLEProxy()

    sys.stderr.write("[getrle-proxy] ready\n")
    sys.stderr.flush()

    stdin  = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        try:
            hdr = _recv_exact(stdin, 4)
        except EOFError:
            break
        num_envs = struct.unpack('!I', hdr)[0]

        n_floats = 3 + NUM_CANDIDATES * 3  # 1083 for 360 candidates
        try:
            raw = _recv_exact(stdin, num_envs * n_floats * 4)
        except EOFError:
            break

        data = np.frombuffer(raw, dtype='>f4').astype(np.float32)  # big-endian → native
        data = data.reshape(num_envs, n_floats)

        out = node.query_batch(data)  # (num_envs, NUM_CANDIDATES * NUM_CHANNELS)

        # Send result in big-endian to match recv protocol
        stdout.write(out.astype('>f4').tobytes())
        stdout.flush()

    rclpy.shutdown()


if __name__ == "__main__":
    main()
