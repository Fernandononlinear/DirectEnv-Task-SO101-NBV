#!/usr/bin/env python3
"""
extract_run.py — Reconstruye la nube acumulada de una corrida NBV DESDE EL ROSBAG.

Fuente fiable (no depende del octree_full.ply, que sale vacío por el bug de
semantic_markers): acumula /nbv/semantic_pointcloud_0 (nubes segmentadas por frame),
voxeliza a `res` (dedup), y usa los eventos /nbv/status para cortar por VISTA.

Genera en la carpeta de la corrida:
  extract/accumulated_view_NN.ply   nube acumulada tras cada vista
  extract/accumulated_final.ply     nube acumulada final
  extract/timeline.csv              vista, viewpoint, coverage, t[s], n_pts

Uso:
  python3 scripts/deploy/extract_run.py outputs/real_runs/<corrida> [--res 0.003]
"""
import os
import sys
import csv
import argparse
import numpy as np

import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String, Int32, Float32


def _storage_id(bagdir):
    import yaml
    meta = os.path.join(bagdir, "metadata.yaml")
    try:
        with open(meta) as f:
            d = yaml.safe_load(f)
        return d["rosbag2_bagfile_information"]["storage_identifier"]
    except Exception:
        return "sqlite3"


def pc2_xyzrgb(msg):
    n = msg.width * msg.height
    if n == 0:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    fmap = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    idx = np.arange(n) * step

    def f32(off):
        cols = np.stack([raw[idx + off + b] for b in range(4)], axis=1)
        return np.frombuffer(np.ascontiguousarray(cols).tobytes(), dtype=np.float32)

    xyz = np.stack([f32(fmap["x"]), f32(fmap["y"]), f32(fmap["z"])], axis=1)
    if "rgb" in fmap:
        off = fmap["rgb"]
        cols = np.stack([raw[idx + off + b] for b in range(4)], axis=1)  # [B,G,R,A]
        rgb = np.stack([cols[:, 2], cols[:, 1], cols[:, 0]], axis=1).astype(np.uint8)
    else:
        rgb = np.full((n, 3), 128, np.uint8)
    ok = np.isfinite(xyz).all(axis=1)
    return xyz[ok], rgb[ok]


def save_ply(path, voxels):
    pts = list(voxels.values())
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for x, y, z, r, g, b in pts:
            f.write(f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}\n")


def main():
    ap = argparse.ArgumentParser(description="Extrae la nube acumulada por vista desde el rosbag")
    ap.add_argument("run", help="carpeta de la corrida (contiene rosbag/)")
    ap.add_argument("--res", type=float, default=0.003, help="tamaño de voxel [m] (dedup)")
    ap.add_argument("--cloud_topic", default="/nbv/semantic_pointcloud_0")
    ap.add_argument("--plant_pos", nargs=3, type=float, default=[0.0, -0.6, 0.0],
                    metavar=("X", "Y", "Z"), help="centro de la planta en base_link [m]")
    ap.add_argument("--crop", type=float, default=0.30,
                    help="semi-lado de la caja de recorte alrededor de la planta [m] "
                         "(0 = sin recorte → toda la escena, MUY pesado con NO_CROP).")
    ap.add_argument("--crop_zmin", type=float, default=0.02,
                    help="z mínimo [m] en base_link: quita el suelo.")
    a = ap.parse_args()
    plant = np.asarray(a.plant_pos, dtype=np.float64)

    bagdir = os.path.join(a.run, "rosbag")
    if not os.path.isdir(bagdir):
        raise SystemExit(f"No hay rosbag en {bagdir}")
    outdir = os.path.join(a.run, "extract")
    os.makedirs(outdir, exist_ok=True)

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bagdir, storage_id=_storage_id(bagdir)),
                rosbag2_py.ConverterOptions("", ""))

    voxels = {}                      # dict voxel-key -> (x,y,z,r,g,b)
    last_vp, last_cov = -1, 0.0
    t0 = None
    view = 0
    rows = []

    def add_cloud(msg):
        xyz, rgb = pc2_xyzrgb(msg)
        if len(xyz) == 0:
            return
        if a.crop > 0:                       # recorte a la planta (post-proceso)
            d = np.abs(xyz - plant)
            keep = (d[:, 0] <= a.crop) & (d[:, 1] <= a.crop) & (d[:, 2] <= a.crop)
            keep &= xyz[:, 2] >= a.crop_zmin
            xyz, rgb = xyz[keep], rgb[keep]
            if len(xyz) == 0:
                return
        keys = np.floor(xyz / a.res).astype(np.int64)
        uk, ui = np.unique(keys, axis=0, return_index=True)
        for row, i in zip(uk, ui):
            voxels[(int(row[0]), int(row[1]), int(row[2]))] = (
                float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2]),
                int(rgb[i, 0]), int(rgb[i, 1]), int(rgb[i, 2]))

    while reader.has_next():
        topic, data, t = reader.read_next()
        if t0 is None:
            t0 = t
        if topic == a.cloud_topic:
            add_cloud(deserialize_message(data, PointCloud2))
        elif topic == "/nbv/current_viewpoint":
            last_vp = int(deserialize_message(data, Int32).data)
        elif topic == "/nbv/coverage_steps":
            last_cov = float(deserialize_message(data, Float32).data)
        elif topic == "/nbv/status":
            view += 1
            st = deserialize_message(data, String).data
            path = os.path.join(outdir, f"accumulated_view_{view:02d}.ply")
            save_ply(path, voxels)
            rows.append([view, last_vp, f"{last_cov:.4f}", f"{(t - t0)/1e9:.2f}",
                         len(voxels), st])
            print(f"vista {view:02d}: vp={last_vp} cov={last_cov:.3f} "
                  f"t={ (t-t0)/1e9:.1f}s  {len(voxels)} pts  ({st})")

    save_ply(os.path.join(outdir, "accumulated_final.ply"), voxels)
    with open(os.path.join(outdir, "timeline.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["view", "viewpoint", "coverage", "t_s", "n_pts", "status"])
        w.writerows(rows)

    print(f"\nFinal: {len(voxels)} pts acumulados en {view} vistas")
    print(f"Guardado en: {outdir}  (accumulated_view_NN.ply, accumulated_final.ply, timeline.csv)")


if __name__ == "__main__":
    main()
