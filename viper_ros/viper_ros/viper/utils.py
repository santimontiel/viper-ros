import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import minmax_scale


def labels_to_colors(label_mask: np.ndarray) -> np.ndarray:
    """Convert label mask to color image using Cityscapes palette."""
    cityscapes_palette = [
        (128, 64,128), (244, 35,232), ( 70, 70, 70), (102,102,156),
        (190,153,153), (153,153,153), (250,170, 30), (220,220,  0),
        (107,142, 35), (152,251,152), ( 70,130,180), (220, 20, 60),
        (255,  0,  0), (  0,  0,142), (  0,  0, 70), (  0, 60,100),
        (  0, 80,100), (  0,  0,230), (119, 11, 32), (  0,  0,  0),
    ]
    h, w = label_mask.shape
    color_image = np.zeros((h, w, 3), dtype=np.uint8)
    for label_id, color in enumerate(cityscapes_palette):
        color_image[label_mask == label_id] = color
    return color_image


def extract_pca_features(
    features: torch.Tensor,
    n_components: int = 3,
) -> torch.Tensor:
    # Ensure the input is on CPU and converted to numpy
    B, C, H, W = features.shape
    
    # Reshape features to (Batch, Channels, H*W)
    projected_heatmap = features.view(B, C, -1).cpu().numpy()
    
    # Initialize output list
    output = []
    
    # Process each batch item
    for heatmap in projected_heatmap:
        # Transpose to make it (H*W, Channels) for PCA
        heatmap_transposed = heatmap.T
        
        # Perform PCA
        pca = PCA(n_components=n_components)
        pca_features = pca.fit_transform(heatmap_transposed)
        
        # Normalize to 0-255 range
        pca_features = minmax_scale(pca_features, feature_range=(0, 255)).astype(np.uint8)
        
        # Reshape back to (n_components, H, W)
        pca_features = pca_features.T.reshape(n_components, H, W)
        
        # Convert to torch tensor
        pca_features = torch.from_numpy(pca_features)
        output.append(pca_features)
    
    # Stack the batch
    pca_features = torch.stack(output, dim=0)
    
    return pca_features