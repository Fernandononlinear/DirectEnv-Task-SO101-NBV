#!/usr/bin/env python3
"""
plant_marker.py — Publica un marcador de la planta (maíz) en RViz para alinear
distancias y punto de mira del LiDAR contra el brazo.

Publica un visualization_msgs/Marker (latched) en /plant_marker, en frame
base_link, en la posición de la planta. Por defecto un cilindro verde que
aproxima el volumen del maíz; opcionalmente el mesh STL real.

Uso (en paralelo con display_arm.launch.py o con el stack real):
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  source /opt/ros/jazzy/setup.bash
  python3 scripts/deploy/plant_marker.py --plant_pos 0.30 0.0 0.15 --height 0.25 --radius 0.06

  # con el mesh real (STL en mm → mesh_scale 0.001):
  python3 scripts/deploy/plant_marker.py --plant_pos 0.30 0.0 0.15 \
      --mesh file:///home/fondecyt/Downloads/planta_imprimible.stl --mesh_scale 0.001

En RViz: Add → By topic → /plant_marker → Marker.  Fixed Frame = base_link.
"""
import argparse
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy
from visualization_msgs.msg import Marker
from std_msgs.msg import ColorRGBA


class PlantMarker(Node):
    def __init__(self, args):
        super().__init__("plant_marker")
        self.args = args
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(Marker, "/plant_marker", qos)
        self.timer = self.create_timer(1.0, self._publish)
        self._publish()
        self.get_logger().info(
            f"plant_marker en {args.plant_pos} (frame {args.frame}), "
            f"{'mesh '+args.mesh if args.mesh else f'cilindro h={args.height} r={args.radius}'}")

    def _publish(self):
        a = self.args
        m = Marker()
        m.header.frame_id = a.frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "plant"
        m.id = 0
        m.action = Marker.ADD
        m.pose.position.x = float(a.plant_pos[0])
        m.pose.position.y = float(a.plant_pos[1])
        m.pose.position.z = float(a.plant_pos[2])
        m.pose.orientation.w = 1.0
        m.color = ColorRGBA(r=0.10, g=0.80, b=0.20, a=0.85)
        if a.mesh:
            m.type = Marker.MESH_RESOURCE
            m.mesh_resource = a.mesh
            m.scale.x = m.scale.y = m.scale.z = float(a.mesh_scale)
        else:
            m.type = Marker.CYLINDER
            m.scale.x = m.scale.y = float(2 * a.radius)  # diámetro
            m.scale.z = float(a.height)
        self.pub.publish(m)


def parse_args():
    p = argparse.ArgumentParser(description="Marcador de la planta para RViz")
    p.add_argument("--plant_pos", nargs=3, type=float, default=[0.30, 0.0, 0.15],
                   metavar=("X", "Y", "Z"), help="Centro de la planta en base_link [m]")
    p.add_argument("--frame", type=str, default="base_link")
    p.add_argument("--height", type=float, default=0.25, help="Altura del cilindro [m]")
    p.add_argument("--radius", type=float, default=0.06, help="Radio del cilindro [m]")
    p.add_argument("--mesh", type=str, default="", help="file:// a un STL/DAE (opcional)")
    p.add_argument("--mesh_scale", type=float, default=0.001, help="Escala del mesh (STL en mm → 0.001)")
    return p.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = PlantMarker(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
