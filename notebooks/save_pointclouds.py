#!/usr/bin/env python3
"""
Guarda nubes de puntos de tres tipos en ~/NBV/NBV_PPO/data/pointclouds/

  cloud_NNNN_raw.npy        (N, 3)  float32  XYZ
  cloud_NNNN_colored.npy    (N, 6)  float32  XYZ + RGB cámara [0,1]
  cloud_NNNN_segmented.npy  (N, 4)  float32  XYZ + clase PTv3 (int→float)

Uso (con ROS2 + Isaac Lab + PTv3 node corriendo):
    python3 save_pointclouds.py
    python3 save_pointclouds.py --count 20        # guarda 20 capturas
    python3 save_pointclouds.py --out /ruta/mia   # carpeta de destino
"""
import argparse
import os
import struct
from datetime import datetime

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2

OUT_DIR = os.path.expanduser('~/NBV/NBV_PPO/data/pointclouds')

# ── parsers ────────────────────────────────────────────────────────────────────

def _parse_xyz(msg: PointCloud2):
    n    = msg.width * msg.height
    raw  = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    fmap = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    idx  = np.arange(n) * step

    xyz = np.empty((n, 3), dtype=np.float32)
    for i, name in enumerate(('x', 'y', 'z')):
        off  = fmap[name]
        cols = np.stack([raw[idx + off + b] for b in range(4)], axis=1)
        xyz[:, i] = np.frombuffer(cols.tobytes(), dtype=np.float32)
    return xyz


def _parse_xyzrgb(msg: PointCloud2):
    xyz = _parse_xyz(msg)
    n   = len(xyz)
    raw  = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    fmap = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    idx  = np.arange(n) * step

    rgb = np.zeros((n, 3), dtype=np.float32)
    if 'rgb' in fmap:
        off    = fmap['rgb']
        cols   = np.stack([raw[idx + off + b] for b in range(4)], axis=1)
        packed = np.frombuffer(cols.tobytes(), dtype=np.uint32)
        rgb[:, 0] = ((packed >> 16) & 0xFF).astype(np.float32) / 255.0
        rgb[:, 1] = ((packed >>  8) & 0xFF).astype(np.float32) / 255.0
        rgb[:, 2] = ( packed        & 0xFF).astype(np.float32) / 255.0
    return xyz, rgb


def _parse_segmented(msg: PointCloud2):
    """
    /nbv/semantic_pointcloud tiene rgb = color de clase (packed uint32).
    Invertimos el color a índice de clase según CLASS_COLORS de ptv3_node.py.
    Devuelve (N, 4): XYZ + clase (float).
    """
    CLASS_COLORS = np.array([
        [255, 215,   0],  # 0
        [  0, 128,   0],  # 1
        [  0, 255,   0],  # 2
        [128,  64,   0],  # 3
        [255, 165,   0],  # 4
        [128,   0, 128],  # 5
    ], dtype=np.uint32)
    CLASS_PACKED = (CLASS_COLORS[:,0] << 16) | (CLASS_COLORS[:,1] << 8) | CLASS_COLORS[:,2]

    xyz, rgb = _parse_xyzrgb(msg)
    n = len(xyz)

    # reconstruir packed uint32 desde rgb float
    raw  = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    fmap = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    idx  = np.arange(n) * step

    packed = np.zeros(n, dtype=np.uint32)
    if 'rgb' in fmap:
        off    = fmap['rgb']
        cols   = np.stack([raw[idx + off + b] for b in range(4)], axis=1)
        packed = np.frombuffer(cols.tobytes(), dtype=np.uint32)

    labels = np.full(n, -1, dtype=np.int32)
    for cls_idx, cp in enumerate(CLASS_PACKED):
        labels[packed == cp] = cls_idx

    return np.concatenate([xyz, labels.reshape(-1, 1).astype(np.float32)], axis=1)


# ── nodo ───────────────────────────────────────────────────────────────────────

class Saver(Node):
    def __init__(self, out_dir: str, target: int):
        super().__init__('pc_saver')
        self.out_dir = out_dir
        self.target  = target
        self.saved   = 0

        self._plant_msg = None
        self._seg_msg   = None
        self._lock_plant = False
        self._lock_seg   = False

        os.makedirs(out_dir, exist_ok=True)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.sub_plant = self.create_subscription(
            PointCloud2, '/nbv/plant_pointcloud',  self._cb_plant, qos)
        self.sub_seg   = self.create_subscription(
            PointCloud2, '/nbv/semantic_pointcloud', self._cb_seg,  qos)

        self.get_logger().info(
            f'Esperando mensajes... guardando {target} captura(s) en {out_dir}')

    def _cb_plant(self, msg):
        if self.saved >= self.target or self._lock_plant:
            return
        self._plant_msg = msg
        self._try_save()

    def _cb_seg(self, msg):
        if self.saved >= self.target or self._lock_seg:
            return
        self._seg_msg = msg
        self._try_save()

    def _try_save(self):
        if self._plant_msg is None or self._seg_msg is None:
            return
        if self.saved >= self.target:
            return
        self._lock_plant = True
        self._lock_seg   = True

        idx  = self.saved
        tag  = f'cloud_{idx:04d}'

        # raw XYZ
        xyz, rgb = _parse_xyzrgb(self._plant_msg)
        valid    = np.isfinite(xyz).all(axis=1)

        raw_path = os.path.join(self.out_dir, f'{tag}_raw.npy')
        np.save(raw_path, xyz[valid])

        # colored XYZRGB
        col_path = os.path.join(self.out_dir, f'{tag}_colored.npy')
        np.save(col_path, np.concatenate([xyz[valid], rgb[valid]], axis=1))

        # segmented XYZ + label
        seg_data = _parse_segmented(self._seg_msg)
        seg_valid = np.isfinite(seg_data[:, :3]).all(axis=1)
        seg_path = os.path.join(self.out_dir, f'{tag}_segmented.npy')
        np.save(seg_path, seg_data[seg_valid])

        self.saved += 1
        self.get_logger().info(
            f'[{self.saved}/{self.target}] guardado: {tag}_*.npy  '
            f'({valid.sum()} pts raw, {seg_valid.sum()} pts seg)')

        self._plant_msg = None
        self._seg_msg   = None
        self._lock_plant = False
        self._lock_seg   = False

    @property
    def done(self):
        return self.saved >= self.target


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=1,
                        help='Número de capturas a guardar.')
    parser.add_argument('--out', default=OUT_DIR,
                        help='Carpeta de destino.')
    args = parser.parse_args()

    rclpy.init()
    node = Saver(args.out, args.count)
    while not node.done:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    print(f'\nCaptura completada → {args.out}')


if __name__ == '__main__':
    main()
