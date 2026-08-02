#!/usr/bin/env python3
"""
lidar_bridge.py — Puente LiDAR físico (Seyond D1-R) → pipeline NBV.

En simulación, Isaac Lab publicaba /nbv/plant_pointcloud directamente (world
frame, xyzrgb). En el robot real ese eslabón no existe: el driver del D1-R
publica /iv_points (frame 'seyond', xyz+intensity). Este nodo lo reemplaza:

    /iv_points  (seyond, xyz+intensity)
        │  1. tf2: transformar seyond → base_link
        │  2. crop a la caja de workspace alrededor de la planta
        │  3. empaquetar a xyzrgb (rgb constante; el D1-R no tiene color)
        ▼
    /nbv/plant_pointcloud  (base_link, xyzrgb)  →  ptv3_node → octree

Requisitos:
  - hardware.launch.py corriendo (publica TF base_link…End_Effector via robot_state_publisher)
  - TF estática End_Effector → seyond publicada (extrínseca del soporte del LiDAR)
  - driver del LiDAR publicando /iv_points  (o fake_lidar_publisher)

Uso (env de sistema con ROS2 + CycloneDDS):
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
  python3 scripts/deploy/lidar_bridge.py --plant_pos 0.30 0.0 0.15 --crop_size 0.5
"""

import argparse
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

import tf2_ros
from rclpy.duration import Duration


def _quat_to_matrix(qx, qy, qz, qw):
    """Cuaternión (x,y,z,w) → matriz de rotación 3x3."""
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = qx * qx * s, qy * qy * s, qz * qz * s
    xy, xz, yz = qx * qy * s, qx * qz * s, qy * qz * s
    wx, wy, wz = qw * qx * s, qw * qy * s, qw * qz * s
    return np.array([
        [1.0 - (yy + zz), xy - wz,          xz + wy],
        [xy + wz,         1.0 - (xx + zz),  yz - wx],
        [xz - wy,         yz + wx,          1.0 - (xx + yy)],
    ], dtype=np.float64)


def _parse_xyz(msg: PointCloud2) -> np.ndarray:
    """Extrae (N,3) float32 xyz de un PointCloud2 arbitrario usando offsets de campo."""
    n = msg.width * msg.height
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    field_map = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    idx = np.arange(n) * step
    xyz = np.empty((n, 3), dtype=np.float32)
    for i, name in enumerate(("x", "y", "z")):
        off = field_map[name]
        cols = np.stack([raw[idx + off + b] for b in range(4)], axis=1)
        xyz[:, i] = np.frombuffer(cols.tobytes(), dtype=np.float32)
    return xyz


def _build_xyzrgb(header: Header, pts: np.ndarray, rgb_u32: np.ndarray) -> PointCloud2:
    """Empaqueta (N,3) xyz + rgb (uint32 0x00RRGGBB) a PointCloud2 xyzrgb (point_step=16)."""
    n = len(pts)
    dt = np.dtype([("x", np.float32), ("y", np.float32),
                   ("z", np.float32), ("rgb", np.float32)])
    arr = np.zeros(n, dtype=dt)
    arr["x"] = pts[:, 0]
    arr["y"] = pts[:, 1]
    arr["z"] = pts[:, 2]
    arr["rgb"] = rgb_u32.view(np.float32)

    out = PointCloud2()
    out.header = header
    out.height = 1
    out.width = n
    out.is_dense = False
    out.is_bigendian = False
    out.fields = [
        PointField(name="x",   offset=0,  datatype=PointField.FLOAT32, count=1),
        PointField(name="y",   offset=4,  datatype=PointField.FLOAT32, count=1),
        PointField(name="z",   offset=8,  datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    out.point_step = 16
    out.row_step = 16 * n
    out.data = arr.tobytes()
    return out


class LidarBridge(Node):
    def __init__(self, args):
        super().__init__("lidar_bridge")
        self.args = args
        self.target_frame = args.target_frame
        self.plant = np.array(args.plant_pos, dtype=np.float64)
        self.crop = float(args.crop_size)
        self.min_range = float(getattr(args, "min_range", 0.03))
        self.crop_zmin = float(getattr(args, "crop_zmin", 0.03))
        self.no_crop   = bool(getattr(args, "no_crop", False))
        r, g, b = args.rgb
        self.rgb_const = np.uint32((int(r) << 16) | (int(g) << 8) | int(b))

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Entrada: BEST_EFFORT acepta al driver del LiDAR (sensor data).
        qos_in = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                            history=HistoryPolicy.KEEP_LAST)
        # Salida: RELIABLE — ptv3_node y RViz subscriben en RELIABLE y un
        # subscriber RELIABLE NO recibe de un publisher BEST_EFFORT.
        qos_out = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(PointCloud2, args.in_topic, self._cb, qos_in)
        self.pub = self.create_publisher(PointCloud2, args.out_topic, qos_out)

        self._warned_tf = False
        self._count = 0
        # Offset de reloj LiDAR→ROS. El D1-R estampa con su uptime (p.ej. 5852 s),
        # no con tiempo ROS, así que lookup_transform(stamp) fallaba SIEMPRE y se
        # caía al "último TF" → puntos en la pose equivocada durante el movimiento.
        # Se estima como el MÍNIMO de (now - stamp): el mínimo ≈ latencia cero.
        self._clock_offset = args.clock_offset
        self._offset_fixed = args.clock_offset is not None
        self._n_dropped = 0
        self.get_logger().info(
            f"lidar_bridge: {args.in_topic} → {args.out_topic} | target={self.target_frame} "
            f"| plant={self.plant.tolist()} crop=±{self.crop}m")

    def _cb(self, msg: PointCloud2):
        src = msg.header.frame_id or "seyond"
        # 1. TF src → target AL TIEMPO REAL DE CAPTURA (crítico con el sensor en
        #    movimiento: usar el último TF desplaza los puntos con el brazo).
        #    El LiDAR estampa con su propio reloj (uptime), así que primero lo
        #    llevamos a tiempo ROS con un offset estimado en línea.
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        now_s = self.get_clock().now().nanoseconds * 1e-9
        if not self._offset_fixed:
            cand = now_s - stamp_s
            if self._clock_offset is None or cand < self._clock_offset:
                self._clock_offset = cand      # mínimo ≈ latencia cero
        off = self._clock_offset or 0.0
        # Si el driver ya estampa en tiempo ROS, el offset es solo la latencia de
        # transporte: en ese caso el stamp ya es correcto y no hay que corregirlo.
        if abs(off) < 5.0:
            off = 0.0
        cap_s = stamp_s + off
        cap_time = rclpy.time.Time(seconds=int(cap_s), nanoseconds=int((cap_s % 1) * 1e9))

        try:
            tf = self.tf_buffer.lookup_transform(
                self.target_frame, src, cap_time,
                timeout=Duration(seconds=float(self.args.tf_timeout)))
        except Exception as e:
            if self.args.allow_latest_tf:
                try:
                    tf = self.tf_buffer.lookup_transform(
                        self.target_frame, src, rclpy.time.Time(),
                        timeout=Duration(seconds=0.2))
                except Exception as e2:
                    if not self._warned_tf:
                        self.get_logger().warn(
                            f"TF {self.target_frame}←{src} no disponible: {e2}.")
                        self._warned_tf = True
                    return
            else:
                # Descartar es MEJOR que colocar los puntos mal.
                self._n_dropped += 1
                if self._n_dropped % 50 == 1:
                    self.get_logger().warn(
                        f"Sin TF en t={cap_s:.3f} (offset={off:.3f}s); nube descartada "
                        f"[{self._n_dropped} descartadas]. {e}")
                return

        t = tf.transform.translation
        q = tf.transform.rotation
        R = _quat_to_matrix(q.x, q.y, q.z, q.w)
        tvec = np.array([t.x, t.y, t.z], dtype=np.float64)

        pts = _parse_xyz(msg).astype(np.float64)
        if len(pts) == 0:
            return
        # filtrar NaN/inf
        finite = np.isfinite(pts).all(axis=1)
        pts = pts[finite]
        # 1.5 filtrar RETORNOS NULOS del RTX LiDAR: los rayos que no pegan en nada se
        # reportan en el ORIGEN del sensor (norm≈0). Todo retorno real tiene
        # norm ≥ nearRange, así que descartamos lo que esté por debajo de min_range.
        if len(pts):
            rng = np.linalg.norm(pts, axis=1)
            pts = pts[rng > self.min_range]
        if len(pts) == 0:
            return
        # 2. transformar a target frame:  p_target = R p_src + t
        pts_t = pts @ R.T + tvec

        # 3. crop a la caja alrededor de la planta (descarta mesa/fondo).
        #    Con --no_crop se pasa TODA la nube (solo transformada a base_link +
        #    filtro de retornos nulos): captura completa para post-procesar luego.
        if self.no_crop:
            pts_t = pts_t.astype(np.float32)
        else:
            d = np.abs(pts_t - self.plant)
            keep = (d[:, 0] <= self.crop) & (d[:, 1] <= self.crop) & (d[:, 2] <= self.crop)
            # excluir el SUELO (y todo lo bajo el margen): en base_link z sube desde 0.
            keep &= pts_t[:, 2] >= self.crop_zmin
            pts_t = pts_t[keep].astype(np.float32)
        if len(pts_t) == 0:
            return

        # 4. empaquetar xyzrgb (rgb constante) y publicar
        rgb = np.full(len(pts_t), self.rgb_const, dtype=np.uint32)
        header = Header()
        # Publicar en TIEMPO ROS (no el uptime del LiDAR): así los nodos aguas
        # abajo (segmentación, octomap) también resuelven bien su TF.
        header.stamp = cap_time.to_msg()
        header.frame_id = self.target_frame
        self.pub.publish(_build_xyzrgb(header, pts_t, rgb))

        self._count += 1
        if self._count % 10 == 0:
            self.get_logger().info(
                f"[bridge] cloud #{self._count}: {len(pts_t)} pts en {self.target_frame} "
                f"(de {len(pts)} tras crop)")


def parse_args():
    p = argparse.ArgumentParser(description="Bridge LiDAR físico → /nbv/plant_pointcloud")
    p.add_argument("--in_topic",  type=str, default="/iv_points")
    p.add_argument("--out_topic", type=str, default="/nbv/plant_pointcloud")
    p.add_argument("--target_frame", type=str, default="base_link",
                   help="Frame world del octree (world=base_link en el robot real)")
    p.add_argument("--plant_pos", nargs=3, type=float, default=[0.30, 0.0, 0.15],
                   metavar=("X", "Y", "Z"), help="Centro de la planta en base_link [m]")
    p.add_argument("--crop_size", type=float, default=0.5,
                   help="Semi-lado de la caja de crop alrededor de la planta [m]")
    p.add_argument("--min_range", type=float, default=0.03,
                   help="Rango mínimo [m] en frame sensor: descarta retornos nulos "
                        "(rayos sin impacto que el RTX LiDAR reporta en el origen)")
    p.add_argument("--crop_zmin", type=float, default=0.03,
                   help="z mínimo [m] en base_link: descarta el suelo y lo que esté debajo")
    p.add_argument("--no_crop", action="store_true",
                   help="NO recortar por zona: pasa TODA la nube (transformada a "
                        "base_link + filtro de retornos nulos). Para captura/postproceso. "
                        "OJO: el octomap a 3mm mapearía TODA la escena → pesado/lento.")
    p.add_argument("--rgb", nargs=3, type=int, default=[128, 128, 128],
                   metavar=("R", "G", "B"),
                   help="Color constante para xyzrgb (el D1-R no tiene color). "
                        "PTv3 fue entrenado con color → posible mismatch sim2real.")
    # --- sincronización de reloj LiDAR ↔ ROS (ver _cb) ---
    p.add_argument("--allow_latest_tf", action="store_true",
                   help="Si no hay TF en el instante de captura, usar el TF más reciente "
                        "en vez de descartar la nube. NO recomendado: con el brazo en "
                        "movimiento coloca los puntos en la pose equivocada (la nube "
                        "'arrastra' y se encaja al detenerse).")
    p.add_argument("--tf_timeout", type=float, default=0.15,
                   help="Espera máxima [s] a que el TF del instante de captura esté disponible")
    p.add_argument("--clock_offset", type=float, default=None,
                   help="Offset fijo [s] ros_time - lidar_stamp. Por defecto se estima "
                        "en línea (mínimo de now-stamp). El D1-R publica su propio reloj "
                        "de uptime, no tiempo ROS.")
    return p.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = LidarBridge(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        # Guardar contra el doble-shutdown al hacer Ctrl-C (el signal handler de
        # rclpy ya puede haber cerrado el contexto → 'rcl_shutdown already called').
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
