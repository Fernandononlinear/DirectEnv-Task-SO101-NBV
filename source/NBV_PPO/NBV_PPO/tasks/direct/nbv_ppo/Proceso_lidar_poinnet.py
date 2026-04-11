import torch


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