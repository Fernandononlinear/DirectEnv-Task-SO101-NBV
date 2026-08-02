#!/usr/bin/env python3
"""
lidar_extrinsic.py — TF estática TUNABLE End_Effector → lidar_optical, para
calibrar la extrínseca del LiDAR real en vivo (reiniciando SOLO este nodo, sin
relanzar el hardware). El driver estampa la nube en 'lidar_optical'.

Convención del Seyond D1-R (datasheet): +Z=adelante (mira), +X=arriba, +Y=derecha.
El objetivo de la calibración: que en RViz (Fixed Frame base_link) (a) el SUELO de
la nube quede plano sobre z=0, y (b) la planta caiga sobre el marcador (adelante),
no hacia atrás.

Uso:
  python3 lidar_extrinsic.py ROLL PITCH YAW [X Y Z] [parent] [child]
  # rad y metros. Defaults: rpy=1.5707963 0 0, xyz=0 0.0577 0.00011,
  #                          parent=End_Effector, child=lidar_optical

Ejemplos de calibración (prueba y mira RViz; reinicia el nodo con Ctrl-C + nuevo):
  python3 lidar_extrinsic.py 1.5707963 0 0            # punto de partida actual
  python3 lidar_extrinsic.py 1.5707963 3.14159 0      # +180° pitch (voltea adelante/atrás)
  python3 lidar_extrinsic.py -1.5707963 0 0           # roll invertido
"""
import sys
import numpy as np
import rclpy
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster
from geometry_msgs.msg import TransformStamped


def rpy_to_quat(r, p, y):
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return (sr * cp * cy - cr * sp * sy,   # x
            cr * sp * cy + sr * cp * sy,   # y
            cr * cp * sy - sr * sp * cy,   # z
            cr * cp * cy + sr * sp * sy)   # w


def main():
    a = sys.argv[1:]
    r, p, y = (float(a[0]), float(a[1]), float(a[2])) if len(a) >= 3 else (1.5707963, 0.0, 0.0)
    x, yv, z = (float(a[3]), float(a[4]), float(a[5])) if len(a) >= 6 else (0.0, 0.0577, 0.00011)
    parent = a[6] if len(a) > 6 else "End_Effector"
    child = a[7] if len(a) > 7 else "lidar_optical"

    rclpy.init()
    n = Node("lidar_extrinsic")
    b = StaticTransformBroadcaster(n)
    t = TransformStamped()
    t.header.stamp = n.get_clock().now().to_msg()
    t.header.frame_id = parent
    t.child_frame_id = child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, yv, z
    qx, qy, qz, qw = rpy_to_quat(r, p, y)
    t.transform.rotation.x, t.transform.rotation.y = qx, qy
    t.transform.rotation.z, t.transform.rotation.w = qz, qw
    b.sendTransform(t)
    n.get_logger().info(f"{parent} -> {child}  rpy=({r}, {p}, {y})  xyz=({x}, {yv}, {z})")
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
