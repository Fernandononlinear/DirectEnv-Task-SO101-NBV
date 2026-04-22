import torch
import numpy as np
import open3d as o3d
import os
import sys

# 1. Setup path BEFORE trying to import pointnet
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 2. Now import without the dot (absolute import)
# Since we added current_dir to sys.path, Python will find pointnet.py
try:
    from pointnet import PointNetSegHead
except ImportError:
    # Fallback for when running as part of a larger package module
    from .pointnet import PointNetSegHead

def pointnet_process(lidar_raw_data, model, device="cuda"):
    """
    Procesa datos crudos del Lidar [num_envs, N, 3] y devuelve etiquetas segmentadas.
    """
    # 1. Filtro Salvavidas (limpieza de NaNs)
    points = torch.nan_to_num(lidar_raw_data, nan=0.0, posinf=10.0, neginf=-10.0)
    
    # 2. Normalización por bloque (Imprescindible para PointNet)
    # Re-escalamos los puntos de cada entorno al rango [0, 1]
    min_val = points.min(dim=1, keepdim=True)[0]
    max_val = points.max(dim=1, keepdim=True)[0]
    denom = max_val - min_val
    denom[denom == 0] = 1.0
    points_norm = (points - min_val) / denom
    
    # 3. Formatear para PointNet: de [B, N, 3] a [B, 3, N]
    points_norm = points_norm.transpose(2, 1).to(device)
    
    # 4. Inferencia
    model.eval()
    with torch.no_grad():
        # La clase PointNetSegHead devuelve: logits, critical_indexes, A_feat
        logits, _, _ = model(points_norm) 
        
        # Logits suele venir como [B, N, M] tras el transpose al final de PointNetSegHead.forward
        seg_labels = torch.argmax(logits, dim=2) # [B, N]
        
    return seg_labels


if __name__ == "__main__":
    # 1. Configuración de parámetros
    path_point_cloud = "/home/fondecyt/NBV/NBV_PPO/debug_raw_lidar/env0_step_0.ply"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes = 11  # Cambia esto al número de clases que use tu modelo
    num_points_lidar = 144  # Cambia esto al número de puntos que tu modelo espera (debe coincidir con el entrenamiento)
    # 2. Instanciar el modelo
    # Asegúrate de que los parámetros coincidan con cómo fue entrenado
    model = PointNetSegHead(
            num_points=num_points_lidar, 
            m=num_classes
        ).to(device)
    
    # OPCIONAL: Cargar pesos si tienes el modelo entrenado
    model.load_state_dict(torch.load("/home/fondecyt/NBV/NBV_PPO/source/NBV_PPO/NBV_PPO/tasks/direct/nbv_ppo/best_model.pth", map_location=device))
    
    # 3. Cargar y preparar la nube de puntos
    if os.path.exists(path_point_cloud):
        pcd = o3d.io.read_point_cloud(path_point_cloud)
        points_np = np.asarray(pcd.points)
        
        if points_np.size == 0:
            print("Error: La nube de puntos está vacía.")
        else:
            # PointNet espera [Batch, N, 3]. Convertimos de [N, 3] -> [1, N, 3]
            points_tensor = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
            
            print(f"Procesando nube con {points_tensor.shape[1]} puntos en {device}...")
            
            # 4. Ejecutar la función
            labels = pointnet_process(points_tensor, model, device=device)
            
            print("¡Éxito! Inferencia completada.")
            print(f"Forma de las etiquetas resultantes: {labels.shape}") # Debería ser [1, N]
            print(f"Clases detectadas: {torch.unique(labels).tolist()}")


            # 5. Visualización de la segmentación
            # Extraemos las etiquetas a numpy y las aplanamos
            labels_np = labels.cpu().numpy().flatten()
            
            # Definir un mapa de colores (puedes añadir más colores si tienes > 11 clases)
            # Colores en formato [R, G, B] normalizados de 0 a 1
            color_map = np.array([
                [1, 0, 0],      # Clase 0: Rojo
                [0, 1, 0],      # Clase 1: Verde
                [0, 0, 1],      # Clase 2: Azul
                [1, 1, 0],      # Clase 3: Amarillo
                [1, 0, 1],      # Clase 4: Magenta
                [0, 1, 1],      # Clase 5: Cyan
                [0.5, 0.5, 0],  # Clase 6: Oliva
                [0.5, 0, 0.5],  # Clase 7: Púrpura
                [0, 0.5, 0.5],  # Clase 8: Teal
                [0.8, 0.2, 0.5],# Clase 9: Rosa
                [0.2, 0.8, 0.3] # Clase 10: Verde Lima
            ])

            # Mapear cada etiqueta a su color correspondiente
            # Si hay una clase fuera del rango del mapa, usará gris [0.5, 0.5, 0.5]
            colors = np.zeros_like(points_np)
            for i in range(len(color_map)):
                colors[labels_np == i] = color_map[i]
            
            # Asignar colores a la nube de puntos de Open3D
            pcd.colors = o3d.utility.Vector3dVector(colors)
            
            print("Abriendo visualizador... (Cierra la ventana para terminar)")
            o3d.visualization.draw_geometries([pcd], 
                                            window_name="PointNet Segmentation",
                                            width=800, height=600)
            
    else:
        print(f"No se encontró el archivo en: {path_point_cloud}")

