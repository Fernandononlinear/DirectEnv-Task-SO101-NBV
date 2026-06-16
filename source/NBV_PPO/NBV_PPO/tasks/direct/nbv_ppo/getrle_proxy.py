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
from std_srvs.srv import Empty as EmptySrv
from semantic_octomap_interfaces.srv import GetRLE  # noqa: E402

NUM_CANDIDATES  = 432  # v2: 36 azimuths × 12 heights
NUM_CHANNELS    = 7    # 6 semantic classes + others
SERVICE_TIMEOUT = 1.5  # seconds per env
RESET_TIMEOUT   = 2.0  # seconds to wait for reset_octomap service
WAIT_FOR_SERVICE_SEC = 30.0  # max time to wait for each /semantic_octomap_i/query_rle

# Message type prefix (1 byte) — protocol v2
MSG_QUERY = 0x00
MSG_RESET = 0x01

# Number of independent octree instances — passed as sys.argv[1] at launch
NUM_ENVS_RUNTIME = int(sys.argv[1]) if len(sys.argv) > 1 else 1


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

        # One client per env → one independent octree per env
        self._clients = [
            self.create_client(GetRLE, f'/semantic_octomap_{i}/query_rle')
            for i in range(NUM_ENVS_RUNTIME)
        ]
        self._reset_clients = [
            self.create_client(EmptySrv, f'/semantic_octomap_{i}/reset_octomap')
            for i in range(NUM_ENVS_RUNTIME)
        ]

        # Wait for ALL query_rle services to be available
        for i, client in enumerate(self._clients):
            waited = 0.0
            while not client.wait_for_service(timeout_sec=1.0):
                waited += 1.0
                sys.stderr.write(
                    f"[getrle-proxy] waiting for /semantic_octomap_{i}/query_rle "
                    f"({waited:.0f}s)\n"
                )
                sys.stderr.flush()
                if waited >= WAIT_FOR_SERVICE_SEC:
                    sys.stderr.write(
                        f"[getrle-proxy] /semantic_octomap_{i}/query_rle not available "
                        f"after {WAIT_FOR_SERVICE_SEC:.0f}s — proceeding anyway\n"
                    )
                    sys.stderr.flush()
                    break

    def reset_all(self) -> bool:
        """Call reset_octomap on every env octree node. Returns True if all succeed."""
        futures = [c.call_async(EmptySrv.Request()) for c in self._reset_clients]
        deadline = time.monotonic() + RESET_TIMEOUT
        while any(not f.done() for f in futures) and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.01)
        ok = all(f.done() and f.result() is not None for f in futures)
        if ok:
            sys.stderr.write("[getrle-proxy] reset_octomap: all octrees cleared.\n")
        else:
            sys.stderr.write("[getrle-proxy] reset_octomap: some nodes timed out.\n")
        sys.stderr.flush()
        return ok

    def query_batch(self, data: np.ndarray) -> np.ndarray:
        """
        data: (num_envs, n_floats) float32 — per env: 3 origin + NUM_CANDIDATES×3 flat.

        Each env queries its own independent octree node (semantic_octomap_i).
        All N futures are fired in parallel before waiting, so total latency ≈
        single-env latency (N nodes process in parallel with no shared mutex).
        """
        num_envs = data.shape[0]
        out = np.zeros((num_envs, NUM_CANDIDATES * NUM_CHANNELS), dtype=np.float32)

        # Build all requests
        reqs = []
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
            reqs.append(req)

        # Fire all futures in parallel (one per independent octree node)
        futures = [
            self._clients[e % len(self._clients)].call_async(reqs[e])
            for e in range(num_envs)
        ]

        # Collect results with shared deadline
        deadline = time.monotonic() + SERVICE_TIMEOUT
        while any(not f.done() for f in futures) and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.01)

        for e, future in enumerate(futures):
            if future.done() and future.result() is not None:
                hist = _rle_list_to_histograms(
                    future.result().rle_list, num_envs=1
                )  # (1, NUM_CANDIDATES, NUM_CHANNELS)
                out[e] = hist[0].flatten()
            else:
                future.cancel()
                try:
                    self._clients[e % len(self._clients)].remove_pending_request(future)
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
        # Read 1-byte message type prefix (protocol v2)
        try:
            type_byte = _recv_exact(stdin, 1)
        except EOFError:
            break
        msg_type = struct.unpack('B', type_byte)[0]

        if msg_type == MSG_RESET:
            # Reset all octrees; send back 1-byte ack
            node.reset_all()
            stdout.write(struct.pack('B', MSG_RESET))
            stdout.flush()
            continue

        # MSG_QUERY: read 4B num_envs then data
        try:
            hdr = _recv_exact(stdin, 4)
        except EOFError:
            break
        num_envs = struct.unpack('!I', hdr)[0]

        n_floats = 3 + NUM_CANDIDATES * 3  # 1083 for 432 candidates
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
