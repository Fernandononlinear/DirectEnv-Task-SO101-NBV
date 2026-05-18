#!/usr/bin/env python3
"""
Captura un mensaje de /nbv/plant_pointcloud y lo guarda como .npy (N, 6) xyzrgb.

Uso (con workspace ROS2 sourceado):
    python3 capture_pointcloud.py
    python3 capture_pointcloud.py --output mi_nube.npy
    python3 capture_pointcloud.py --count 5   # guarda 5 nubes: cloud_0.npy ... cloud_4.npy
"""
import argparse
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2


def parse_xyzrgb(msg: PointCloud2):
    n = msg.width * msg.height
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    field_map = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    idx = np.arange(n) * step

    xyz = np.empty((n, 3), dtype=np.float32)
    for i, name in enumerate(('x', 'y', 'z')):
        off = field_map[name]
        cols = np.stack([raw[idx + off + b] for b in range(4)], axis=1)
        xyz[:, i] = np.frombuffer(cols.tobytes(), dtype=np.float32)

    rgb = np.zeros((n, 3), dtype=np.float32)
    if 'rgb' in field_map:
        off = field_map['rgb']
        cols = np.stack([raw[idx + off + b] for b in range(4)], axis=1)
        packed = np.frombuffer(cols.tobytes(), dtype=np.uint32)
        rgb[:, 0] = ((packed >> 16) & 0xFF).astype(np.float32) / 255.0
        rgb[:, 1] = ((packed >>  8) & 0xFF).astype(np.float32) / 255.0
        rgb[:, 2] = ( packed        & 0xFF).astype(np.float32) / 255.0

    return xyz, rgb


class Capturer(Node):
    def __init__(self, output_base: str, count: int):
        super().__init__('pc_capturer')
        self.output_base = output_base
        self.target_count = count
        self.saved = 0
        self.sub = self.create_subscription(
            PointCloud2, '/nbv/plant_pointcloud', self._cb, 10)
        self.get_logger().info(
            f'Esperando {count} mensaje(s) de /nbv/plant_pointcloud...')

    def _cb(self, msg: PointCloud2):
        if self.saved >= self.target_count:
            return
        xyz, rgb = parse_xyzrgb(msg)
        valid = np.isfinite(xyz).all(axis=1)
        data = np.concatenate([xyz[valid], rgb[valid]], axis=1)  # (N, 6)

        if self.target_count == 1:
            path = self.output_base
        else:
            base, ext = (self.output_base.rsplit('.', 1)
                         if '.' in self.output_base else (self.output_base, 'npy'))
            path = f"{base}_{self.saved}.{ext}"

        np.save(path, data)
        self.saved += 1
        self.get_logger().info(
            f'[{self.saved}/{self.target_count}] {data.shape[0]} pts → {path}')

    @property
    def done(self):
        return self.saved >= self.target_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='cloud.npy',
                        help='Archivo de salida (.npy). Con --count>1 se añade índice.')
    parser.add_argument('--count', type=int, default=1,
                        help='Número de nubes a capturar.')
    args = parser.parse_args()

    rclpy.init()
    node = Capturer(args.output, args.count)
    while not node.done:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    print('Captura completada.')


if __name__ == '__main__':
    main()
