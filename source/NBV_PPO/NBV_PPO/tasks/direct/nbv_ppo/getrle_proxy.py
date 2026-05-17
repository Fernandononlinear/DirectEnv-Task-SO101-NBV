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
    num_envs × (303 × 4B float32):
        [origin_x, origin_y, origin_z,  ← 3 floats
         c0x, c0y, c0z, ..., c99x, c99y, c99z]  ← 300 floats (100 candidates × 3)

  TX per batch:
    num_envs × (700 × 4B float32):
        semantic histogram per candidate (100 × 7), flattened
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

NUM_CANDIDATES  = 100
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

        Strategy: ONE service call carrying num_envs × NUM_CANDIDATES end_points.
        The origin field of the request is unused (we encode per-env origins by
        offsetting candidates with their env's origin client-side — already done
        in nbv_ppo_env._query_getrle_obs). We pass the first env's origin as a
        placeholder; the C++ service uses the same origin for all rays.

        NOTE: To support per-env origins properly we would need a service that
        takes origin[], not Point. For now we issue one call per env but with
        a much larger timeout, plus the wait_for_service in __init__ so the
        first call is not lost.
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

            # Diagnostic: confirm we are actually sending NUM_CANDIDATES end_points
            if e == 0 and num_envs > 0:
                sys.stderr.write(
                    f"[getrle-proxy] send env=0 origin=({req.origin.x:.2f},"
                    f"{req.origin.y:.2f},{req.origin.z:.2f}) "
                    f"n_end_points={len(req.end_points)} "
                    f"first_ep=({req.end_points[0].x:.2f},"
                    f"{req.end_points[0].y:.2f},{req.end_points[0].z:.2f}) "
                    f"if any\n"
                )
                sys.stderr.flush()

            future = self._client.call_async(req)
            deadline = time.monotonic() + SERVICE_TIMEOUT
            while not future.done() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.01)

            if not future.done() or future.result() is None:
                continue  # leave zeros for this env

            hist = _rle_list_to_histograms(
                future.result().rle_list, num_envs=1
            )  # (1, 100, 7)
            out[e] = hist[0].flatten()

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

        try:
            raw = _recv_exact(stdin, num_envs * 303 * 4)
        except EOFError:
            break

        data = np.frombuffer(raw, dtype='>f4').astype(np.float32)  # big-endian → native
        data = data.reshape(num_envs, 303)

        out = node.query_batch(data)  # (num_envs, 700)

        # Send result in big-endian to match recv protocol
        stdout.write(out.astype('>f4').tobytes())
        stdout.flush()

    rclpy.shutdown()


if __name__ == "__main__":
    main()
