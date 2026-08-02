#!/bin/bash

# Limpiar cualquier ROS previo que contamine

unset ROS_DISTRO

unset ROS_VERSION  

unset ROS_PYTHON_VERSION

unset AMENT_PREFIX_PATH

unset COLCON_PREFIX_PATH



# Remover humble del PYTHONPATH y LD_LIBRARY_PATH si estaba

export PYTHONPATH=$(echo $PYTHONPATH | tr ':' '\n' | grep -v "/opt/ros/humble" | grep -v "isaacsim.ros2.bridge/humble" | paste -sd ':' -)

export LD_LIBRARY_PATH=$(echo $LD_LIBRARY_PATH | tr ':' '\n' | grep -v "/opt/ros/humble" | grep -v "isaacsim.ros2.bridge/humble" | paste -sd ':' -)



# Usar Jazzy — tanto el interno de Isaac Sim como el del sistema si existe

export ROS_DISTRO=jazzy

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp



# Librerías C++ de Jazzy interno de Isaac Sim

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:${ISAACSIM_PATH:-$HOME/isaacsim}/exts/isaacsim.ros2.bridge/jazzy/lib



# ROS_DOMAIN_ID debe ser el mismo en Isaac Lab Y en el container

export ROS_DOMAIN_ID=0



echo "✅ ROS2 Jazzy configurado para Isaac Lab"

echo "   ROS_DISTRO=$ROS_DISTRO"

echo "   ROS_DOMAIN_ID=$ROS_DOMAIN_ID"

# ... (mantén tus unsets previos)

# 1. Priorizar el rclpy interno de Isaac Sim (el que es compatible con Python 3.11)
export ISAAC_ROS_PATH=${ISAACSIM_PATH:-$HOME/isaacsim}/exts/isaacsim.ros2.bridge/jazzy/rclpy
export PYTHONPATH=$ISAAC_ROS_PATH:$PYTHONPATH

# 2. Añadir las librerías de soporte C++ de Isaac Sim
export LD_LIBRARY_PATH=${ISAACSIM_PATH:-$HOME/isaacsim}/exts/isaacsim.ros2.bridge/jazzy/lib:$LD_LIBRARY_PATH

# 3. Configuración básica de ROS
export ROS_DISTRO=jazzy
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

echo "🚀 Entorno optimizado: Usando rclpy interno de Isaac Sim (Python 3.11)"

# NOTE: FASTRTPS_DEFAULT_PROFILES_FILE is no longer needed.
# We switched to CycloneDDS because FastDDS on Jazzy has a wire-format bug
# serializing geometry_msgs/Point[] between rclpy and rclcpp (origin field
# shifts 8 bytes earlier on deserialization). CycloneDDS handles it correctly.
unset FASTRTPS_DEFAULT_PROFILES_FILE
echo "   RMW_IMPLEMENTATION=$RMW_IMPLEMENTATION (CycloneDDS — fixes Point[] bug)"