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
SERVICE_TIMEOUT = 0.05  # seconds per env batch


def _rle_to_histogram(rle_response) -> np.ndarray:
    """Convert GetRLE response → (NUM_CANDIDATES, NUM_CHANNELS) float32."""
    hist = np.zeros((NUM_CANDIDATES, NUM_CHANNELS), dtype=np.float32)
    for i, ray_rle in enumerate(rle_response.rle_list[:NUM_CANDIDATES]):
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
        hist[i] = h
    return hist


class GetRLEProxy(Node):
    def __init__(self):
        super().__init__('getrle_proxy')
        self._client = self.create_client(GetRLE, '/semantic_octomap/query_rle')

    def query_env(self, origin: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """
        origin:     (3,)    float32 — LiDAR world position
        candidates: (100,3) float32 — viewpoint candidates in world frame
        Returns:    (100,7) float32 — semantic histogram per candidate
        """
        req = GetRLE.Request()
        req.origin = Point(x=float(origin[0]),
                           y=float(origin[1]),
                           z=float(origin[2]))
        req.end_points = [
            Point(x=float(c[0]), y=float(c[1]), z=float(c[2]))
            for c in candidates
        ]

        future = self._client.call_async(req)
        deadline = time.monotonic() + SERVICE_TIMEOUT
        while not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.005)

        if not future.done() or future.result() is None:
            return np.zeros((NUM_CANDIDATES, NUM_CHANNELS), dtype=np.float32)

        return _rle_to_histogram(future.result())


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

        out = np.zeros((num_envs, NUM_CANDIDATES * NUM_CHANNELS), dtype=np.float32)
        for e in range(num_envs):
            origin     = data[e, :3]
            candidates = data[e, 3:].reshape(NUM_CANDIDATES, 3)
            hist       = node.query_env(origin, candidates)   # (100, 7)
            out[e]     = hist.flatten()

        # Send result in big-endian to match recv protocol
        stdout.write(out.astype('>f4').tobytes())
        stdout.flush()

    rclpy.shutdown()


if __name__ == "__main__":
    main()
