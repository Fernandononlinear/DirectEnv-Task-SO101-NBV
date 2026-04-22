#!/bin/bash
# Limpiar cualquier ROS previo que contamine
unset ROS_DISTRO
unset ROS_VERSION  
unset ROS_PYTHON_VERSION
unset AMENT_PREFIX_PATH
unset COLCON_PREFIX_PATH

# Remover jazzy del PYTHONPATH si estaba
export PYTHONPATH=$(echo $PYTHONPATH | tr ':' '\n' | grep -v "/opt/ros/jazzy" | grep -v "isaacsim.ros2.bridge/jazzy" | paste -sd ':' -)
export LD_LIBRARY_PATH=$(echo $LD_LIBRARY_PATH | tr ':' '\n' | grep -v "/opt/ros/jazzy" | grep -v "isaacsim.ros2.bridge/jazzy" | paste -sd ':' -)

# Usar Humble — tanto el interno de Isaac Sim como el del sistema si existe
export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

# Librerías C++ de Humble interno de Isaac Sim
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/fondecyt/isaacsim/exts/isaacsim.ros2.bridge/humble/lib

# ROS_DOMAIN_ID debe ser el mismo en Isaac Lab Y en el container
export ROS_DOMAIN_ID=0

echo "✅ ROS2 Humble configurado para Isaac Lab"
echo "   ROS_DISTRO=$ROS_DISTRO"
echo "   ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
