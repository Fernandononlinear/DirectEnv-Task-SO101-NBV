#!/usr/bin/env python3
"""
diagnose_ros2.py
================
Corre ANTES de lanzar Isaac Sim para diagnosticar el problema de rclpy.
Muestra exactamente qué rutas están disponibles y cuál deberías usar.

Uso:
    python diagnose_ros2.py
"""

import os
import sys
import subprocess
from pathlib import Path

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)

# ─── 1. Variables de entorno actuales ────────────────────────
section("Variables de entorno ROS2 actuales")
for var in ["ROS_DISTRO", "RMW_IMPLEMENTATION", "LD_LIBRARY_PATH", "PYTHONPATH"]:
    val = os.environ.get(var, "❌ NO DEFINIDA")
    if var in ["LD_LIBRARY_PATH", "PYTHONPATH"] and val != "❌ NO DEFINIDA":
        # Mostrar solo las partes relevantes
        parts = [p for p in val.split(":") if "ros" in p.lower() or "isaac" in p.lower()]
        val = "\n    ".join(parts) if parts else "(sin rutas de ROS/Isaac)"
    print(f"  {var}: {val}")

# ─── 2. Buscar libs de Isaac Sim bridge ──────────────────────
section("Buscando isaacsim.ros2.bridge")
isaac_base = Path("/home/fondecyt/isaacsim/exts/isaacsim.ros2.bridge")
if isaac_base.exists():
    print(f"  ✅ Directorio del bridge: {isaac_base}")
    for distro in ["humble", "jazzy", "foxy"]:
        distro_path = isaac_base / distro / "lib"
        if distro_path.exists():
            libs = list(distro_path.glob("*.so*"))
            print(f"  📦 {distro}/lib → {len(libs)} librerías encontradas")
            # Buscar librería de rmw
            rmw_libs = [l.name for l in libs if "rmw" in l.name]
            if rmw_libs:
                print(f"     RMW libs: {rmw_libs[:3]}")
else:
    print(f"  ❌ No encontrado: {isaac_base}")

# ─── 3. Buscar rclpy en el sistema ───────────────────────────
section("Buscando rclpy (.so) en el sistema")
search_paths = [
    "/opt/ros",
    "/home/fondecyt/isaacsim/exts/isaacsim.ros2.bridge",
    "/jazzy",
    "/humble",
]

found_rclpy = []
for base in search_paths:
    base_path = Path(base)
    if base_path.exists():
        for so_file in base_path.rglob("_rclpy_pybind11*.so"):
            found_rclpy.append(so_file)
            print(f"  ✅ Encontrado: {so_file}")

if not found_rclpy:
    print("  ❌ No se encontró _rclpy_pybind11*.so en ninguna ruta conocida")

# ─── 4. Buscar paquetes Python de rclpy ──────────────────────
section("Buscando rclpy como paquete Python")
rclpy_dirs = []
for base in search_paths:
    base_path = Path(base)
    if base_path.exists():
        for rclpy_dir in base_path.rglob("rclpy"):
            if rclpy_dir.is_dir() and (rclpy_dir / "__init__.py").exists():
                rclpy_dirs.append(rclpy_dir)
                print(f"  📦 rclpy package: {rclpy_dir}")

# ─── 5. Intentar importar con diferentes PYTHONPATH ──────────
section("Probando importación de rclpy")
if rclpy_dirs:
    for rclpy_dir in rclpy_dirs:
        test_path = str(rclpy_dir.parent)
        result = subprocess.run(
            [sys.executable, "-c", "import rclpy; print('OK')"],
            env={**os.environ, "PYTHONPATH": f"{test_path}:{os.environ.get('PYTHONPATH', '')}"},
            capture_output=True, text=True
        )
        if "OK" in result.stdout:
            print(f"  ✅ FUNCIONA con PYTHONPATH={test_path}")
            print(f"     → Agregar esto a launch_nbv.sh:")
            print(f"       export PYTHONPATH={test_path}:$PYTHONPATH")
        else:
            print(f"  ❌ Falla con PYTHONPATH={test_path}")
            if result.stderr:
                # Mostrar solo la primera línea del error
                print(f"     Error: {result.stderr.strip().split(chr(10))[0]}")
else:
    print("  ⚠️  No se encontraron instalaciones de rclpy para probar")

# ─── 6. Recomendación final ───────────────────────────────────
section("Recomendación")
print("""
  Opciones en orden de preferencia:

  OPCIÓN A — Si tienes ROS2 Humble en /opt/ros/humble:
    source /opt/ros/humble/setup.bash
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export LD_LIBRARY_PATH=/home/fondecyt/isaacsim/exts/isaacsim.ros2.bridge/humble/lib:$LD_LIBRARY_PATH
    python scripts/skrl/train.py ...

  OPCIÓN B — Solo con las libs internas de Isaac Sim (sin instalar ROS):
    # Busca la ruta de rclpy arriba (sección "Buscando rclpy como paquete Python")
    # y agrégala al PYTHONPATH + LD_LIBRARY_PATH

  OPCIÓN C — Usar Docker con ROS2 Humble + Isaac Sim:
    # Más confiable para producción; en el Docker ya tienes todo configurado
    # Asegúrate de que el Docker tenga acceso a la GPU con --gpus all

  OPCIÓN D — Entrenar SIN ROS2 (modo degradado):
    # El código ya funciona en modo sin bridge (_ros_enabled=False)
    # El Octomap quedará siempre en 0.5 (desconocido)
    # Útil para validar que el RL aprende antes de conectar el mapa
""")