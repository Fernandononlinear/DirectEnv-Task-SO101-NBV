#!/usr/bin/env python3
"""
display_arm.launch.py — Escena de alineación en RViz (SIN hardware real).

Muestra el modelo del SO-100 en RViz, poseable con sliders, más el frame del
LiDAR (`seyond`, extrínseca V2) para modelar distancias / punto de mira contra
la planta. Útil para alinear el LiDAR y decidir la pose home/park.

NO correr junto con hardware.launch.py (ambos publican robot_description/joint_states).

Uso:
    ros2 launch scripts/deploy/display_arm.launch.py
    ros2 launch scripts/deploy/display_arm.launch.py gui:=false   # sin sliders (home=0)
"""
import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def setup(context, *args, **kwargs):
    desc = get_package_share_directory("so_arm_100_description")
    xacro_file = os.path.join(desc, "urdf", "so_arm_100_5dof.urdf.xacro")
    robot_desc = xacro.process_file(xacro_file).toprettyxml(indent="  ")
    rd = {"robot_description": ParameterValue(robot_desc, value_type=str)}

    rviz_cfg = os.path.join(desc, "rviz", "so_arm_100.rviz")
    use_gui = LaunchConfiguration("gui").perform(context) == "true"
    jsp_pkg = "joint_state_publisher_gui" if use_gui else "joint_state_publisher"

    nodes = [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             output="screen", parameters=[rd]),
        Node(package=jsp_pkg, executable=jsp_pkg, output="screen"),
        # Extrínseca End_Effector -> seyond (LiDAR), derivada del URDF Onshape V2.
        # Desactívala con lidar_tf:=false para publicarla tú aparte (tuning en vivo).
        Node(package="tf2_ros", executable="static_transform_publisher",
             condition=IfCondition(LaunchConfiguration("lidar_tf")),
             arguments=["--x", "0.0", "--y", "0.0", "--z", "0.011",
                        "--roll", "1.5708", "--pitch", "3.14159", "--yaw", "0",
                        "--frame-id", "End_Effector", "--child-frame-id", "seyond"]),
        Node(package="rviz2", executable="rviz2", output="screen",
             condition=IfCondition(LaunchConfiguration("rviz")),
             arguments=["-d", rviz_cfg]),
    ]
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="false",
                              description="true = sliders para posar el brazo (requiere ros-jazzy-joint-state-publisher-gui)"),
        DeclareLaunchArgument("lidar_tf", default_value="true",
                              description="false = no publicar End_Effector→seyond (la publicas tú aparte para tunear)"),
        DeclareLaunchArgument("rviz", default_value="true",
                              description="false = no abrir el RViz interno (usa uno propio con otra config)"),
        OpaqueFunction(function=setup),
    ])
