#!/usr/bin/env python3
"""
hardware_lidar.launch.py — Bring-up del SO-100 REAL con el URDF DEL TWIN.

Igual que so_arm_100_bringup/hardware.launch.py PERO robot_state_publisher usa el
URDF del digital twin (so_arm_100_lidar.urdf: LiDAR injertado, SIN pinza). Así:

  • RViz muestra el MISMO modelo que Isaac Sim (LiDAR visible, sin gripper).
  • La TF incluye base_link→…→End_Effector→centro_optico→lidar_frame → la nube
    del LiDAR (estampada en 'lidar_frame') se transforma a base_link.

CLAVE: en Jazzy el controller_manager toma el robot_description DEL TOPIC (el que
publica robot_state_publisher), no de su parámetro. Por eso NO sirve darles URDF
distintos (daba "no 'ros2_control' tag found"). Solución: UN SOLO URDF = el del
twin CON el bloque <ros2_control> real injertado. Ese único robot_description
sirve para RSP (TF+visual con LiDAR) y para controller_manager (servos). Los
joints del twin (Shoulder_Rotation…Wrist_Roll) coinciden con los del ros2_control
real (el Gripper ya está bypasseado allí).

Uso:
  ros2 launch <ruta>/hardware_lidar.launch.py serial_port:=/dev/ttyACM0 servo_speed:=300
"""
import os
import re
import xacro

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# URDF del twin (LiDAR, sin pinza). Rutas de malla absolutas → no requiere paquete.
TWIN_URDF = os.path.expanduser(
    "~/so101-movimiento/so100_lidar_description/urdf/so_arm_100_lidar.urdf")


def generate_launch_description():
    args = [
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('serial_baudrate', default_value='1000000'),
        DeclareLaunchArgument('servo_speed', default_value='300'),
        DeclareLaunchArgument('servo_acceleration', default_value='50'),
        DeclareLaunchArgument('twin_urdf', default_value=TWIN_URDF),
    ]

    def setup(context, *a, **k):
        moveit_cfg = get_package_share_directory('so_arm_100_moveit_config')

        # 1) Procesar el xacro REAL para obtener el bloque <ros2_control> expandido
        #    (plugin SOARM100Interface + serial params + 5 joints).
        real_xacro = os.path.join(moveit_cfg, 'config', 'so_arm_100.urdf.xacro')
        real_xml = xacro.process_file(real_xacro, mappings={
            'use_fake_hardware': 'false',
            'serial_port':       LaunchConfiguration('serial_port').perform(context),
            'serial_baudrate':   LaunchConfiguration('serial_baudrate').perform(context),
            'servo_speed':       LaunchConfiguration('servo_speed').perform(context),
            'servo_acceleration':LaunchConfiguration('servo_acceleration').perform(context),
        }).toprettyxml(indent='  ')
        m = re.search(r'<ros2_control\b.*?</ros2_control>', real_xml, re.DOTALL)
        if not m:
            raise RuntimeError("No se encontró <ros2_control> en el URDF real")
        ros2_control_block = m.group(0)

        # 2) Injertar el bloque en el URDF del twin (antes de </robot>) → URDF ÚNICO.
        twin_path = LaunchConfiguration('twin_urdf').perform(context)
        with open(twin_path, 'r') as f:
            twin_xml = f.read()
        # RViz (resource_retriever) exige esquema URI en las mallas: la ruta pelada
        # absoluta del URDF del twin (/home/...) falla con "Could not load mesh
        # resource". Reescribir a file:// SOLO en memoria (no tocamos el .urdf en
        # disco → Isaac Sim, que sí lee la ruta pelada, sigue intacto).
        twin_xml = re.sub(r'filename="(/[^"]+)"', r'filename="file://\1"', twin_xml)
        # NOTA: el frame de la nube 'lidar_optical' NO se define aquí. Se publica como
        # TF estática TUNABLE con scripts/deploy/lidar_extrinsic.py (End_Effector →
        # lidar_optical) para poder CALIBRAR la extrínseca en vivo sin relanzar el
        # hardware. Las mallas del LiDAR siguen colgando de centro_optico (sin tocar).
        merged_xml = twin_xml.replace('</robot>', ros2_control_block + '\n</robot>')
        robot_description = {'robot_description': ParameterValue(merged_xml, value_type=str)}

        ros2_control_file = os.path.join(moveit_cfg, 'config', 'hardware_controllers.yaml')

        robot_state_publisher = Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            output='screen', parameters=[robot_description],
        )
        controller_manager = Node(
            package='controller_manager', executable='ros2_control_node',
            parameters=[robot_description, ros2_control_file],
            output='screen',
        )
        jsb = Node(package='controller_manager', executable='spawner',
                   arguments=['joint_state_broadcaster', '-c', '/controller_manager'])
        arm = Node(package='controller_manager', executable='spawner',
                   arguments=['arm_controller', '-c', '/controller_manager'], output='screen')

        # arm_controller tras el joint_state_broadcaster. (Sin gripper_controller:
        # el Gripper está bypasseado en el ros2_control real.)
        after_jsb = RegisterEventHandler(OnProcessExit(target_action=jsb, on_exit=[arm]))
        return [robot_state_publisher, controller_manager, jsb, after_jsb]

    return LaunchDescription([*args, OpaqueFunction(function=setup)])
