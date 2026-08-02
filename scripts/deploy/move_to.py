#!/usr/bin/env python3
"""
move_to.py — mueve el SO-100 a una pose de juntas (para probar comportamiento/torque).

Publica una JointTrajectory de 1 punto a /arm_controller/joint_trajectory.
Requiere hardware.launch corriendo (arm_controller activo). Salta MoveIt
(no chequea límites URDF) → útil para explorar poses y ver qué sostiene el brazo.

Uso:
  python3 scripts/deploy/move_to.py SR SP EL WP WR [dur_s]
    SR=Shoulder_Rotation  SP=Shoulder_Pitch  EL=Elbow  WP=Wrist_Pitch  WR=Wrist_Roll  [rad]

Ej:  python3 scripts/deploy/move_to.py 0 0.5 -0.5 0 0
     python3 scripts/deploy/move_to.py 0.75 0.5 -0.5 -0.8 0 5
"""
import sys
import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

JOINTS = ["Shoulder_Rotation", "Shoulder_Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]


def main():
    a = sys.argv[1:]
    if len(a) < 5:
        print("uso: move_to.py SR SP EL WP WR [dur_s]")
        return
    q = [float(x) for x in a[:5]]
    dur = float(a[5]) if len(a) > 5 else 4.0

    rclpy.init()
    n = Node("move_to")
    pub = n.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
    for _ in range(50):
        if pub.get_subscription_count() > 0:
            break
        rclpy.spin_once(n, timeout_sec=0.1)
    if pub.get_subscription_count() == 0:
        n.get_logger().error("Nadie suscrito a /arm_controller/joint_trajectory (¿hardware.launch corriendo?)")
        n.destroy_node(); rclpy.shutdown(); return

    t = JointTrajectory()
    t.joint_names = JOINTS
    p = JointTrajectoryPoint()
    p.positions = q
    p.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1) * 1e9))
    t.points = [p]
    pub.publish(t)
    n.get_logger().info(f"→ {dict(zip(JOINTS, q))}  en {dur}s")

    end = n.get_clock().now().nanoseconds + int((dur + 1) * 1e9)
    while rclpy.ok() and n.get_clock().now().nanoseconds < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
