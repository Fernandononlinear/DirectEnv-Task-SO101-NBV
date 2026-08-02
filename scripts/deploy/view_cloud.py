#!/usr/bin/env python3
"""
view_cloud.py — Visualiza la nube acumulada (.ply xyzrgb) de una corrida NBV.

Uso:
  python3 scripts/deploy/view_cloud.py outputs/real_runs/planta_maiz_01           # muestra octree_full.ply
  python3 scripts/deploy/view_cloud.py .../octree_full.ply                        # un .ply concreto
  python3 scripts/deploy/view_cloud.py <carpeta_o_ply> --save nube.png            # render a PNG (headless)
  python3 scripts/deploy/view_cloud.py <carpeta> --file view_06.ply               # otra vista

Interactivo (rota/zoom) si hay DISPLAY; con --save genera un PNG.
"""
import os
import argparse
import numpy as np


def load_ply(path):
    """Carga un .ply ASCII xyzrgb → (xyz Nx3 float, rgb Nx3 [0,1])."""
    with open(path) as f:
        lines = f.read().splitlines()
    hi = next(i for i, l in enumerate(lines) if l.strip() == "end_header")
    n = next(int(l.split()[-1]) for l in lines[:hi] if l.startswith("element vertex"))
    rows = [list(map(float, l.split()[:6])) for l in lines[hi + 1:hi + 1 + n] if l.strip()]
    arr = np.asarray(rows, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return arr[:, :3], np.clip(arr[:, 3:6] / 255.0, 0, 1)


def main():
    ap = argparse.ArgumentParser(description="Visualizador de la nube acumulada NBV")
    ap.add_argument("path", help="carpeta de la corrida o un .ply")
    ap.add_argument("--file", default="octree_full.ply",
                    help="si 'path' es carpeta, qué .ply abrir (default octree_full.ply)")
    ap.add_argument("--save", default="", help="guardar PNG en vez de mostrar ventana")
    ap.add_argument("--point-size", type=float, default=12.0)
    a = ap.parse_args()

    path = a.path
    if os.path.isdir(path):
        cand = os.path.join(path, a.file)
        if not os.path.exists(cand):
            # Fallback: si no está octree_full.ply (corrida incompleta), usar la
            # ÚLTIMA vista disponible (la más acumulada).
            import glob
            views = sorted(glob.glob(os.path.join(path, "view_*.ply")))
            if not views:
                raise SystemExit(f"No hay nubes en {path}")
            cand = views[-1]
            print(f"[aviso] {a.file} no existe → usando {os.path.basename(cand)} "
                  f"(última vista; la corrida no terminó)")
        path = cand
    if not os.path.exists(path):
        raise SystemExit(f"No existe: {path}")

    xyz, rgb = load_ply(path)
    print(f"{os.path.basename(path)}: {len(xyz)} puntos")
    if len(xyz) == 0:
        raise SystemExit("Nube vacía.")

    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=rgb, s=a.point_size,
               depthshade=False, edgecolors="none")
    # aspecto igual (para que no se deforme la planta)
    ranges = xyz.max(axis=0) - xyz.min(axis=0)
    ax.set_box_aspect(np.where(ranges > 1e-6, ranges, 1.0))
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    ax.set_title(f"{os.path.basename(path)} — {len(xyz)} pts (color = clase semántica)")
    ax.view_init(elev=20, azim=-60)
    fig.tight_layout()

    if a.save:
        fig.savefig(a.save, dpi=130)
        print(f"PNG → {os.path.abspath(a.save)}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
