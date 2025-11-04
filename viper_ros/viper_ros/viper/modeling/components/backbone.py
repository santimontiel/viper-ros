# from typing import Literal

# import rootutils
# import torch
# import os
# import torch.nn as nn

# rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# PATH_TO_LOCAL_DINO = "/workspace/dinov3"

# class DinoV3Backbone(nn.Module):
#     def __init__(
#         self,
#         arch_name: str = "vitb16",
#         out_indices: Literal["last", "four_last", "four_even_intervals"] = "four_last",
#         freeze: bool = False,
#         checkpoint_dir: str = "/workspace/checkpoints/",
#     ):
#         super().__init__()
#         assert arch_name in ["vits16", "vits16plus", "vitb16", "vitl16"], "Invalid model name"
#         self.arch_name = arch_name
#         arch = f"dinov3_{self.arch_name}"
#         assert os.path.isdir(checkpoint_dir), f"Checkpoint dir not found: {checkpoint_dir}"

#         # Collect candidate checkpoint files containing the model name.
#         exts = (".pth", ".pt", ".ckpt")
#         candidates = [
#             os.path.join(checkpoint_dir, f)
#             for f in os.listdir(checkpoint_dir)
#             if self.arch_name in f and f.endswith(exts)
#         ]
#         assert len(candidates) > 0, (
#             f"No checkpoint file containing '{self.arch_name}' found in {checkpoint_dir}"
#         )

#         # If multiple, pick the most recently modified.
#         candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
#         self.checkpoint_path = candidates[0]

#         # Load the model from the checkpoint.
#         self.backbone = torch.hub.load(
#             PATH_TO_LOCAL_DINO,
#             arch,
#             source="local",
#             weights=self.checkpoint_path,
#         )
#         self.out_indices = self._get_out_indices(mode=out_indices)

#         # Freeze the backbone parameters.
#         if freeze:
#             for param in self.backbone.parameters():
#                 param.requires_grad = False

#     def _get_out_indices(
#         self,
#         mode: Literal["last", "four_last", "four_even_intervals"] = "last",
#     ):
#         assert mode in ["last", "four_last", "four_even_intervals"], (
#             "Invalid mode specified"
#         )
#         num_blocks = getattr(self.backbone, "num_blocks", 12)
#         if mode == "last":
#             return [num_blocks - 1]
#         elif mode == "four_last":
#             return list(range(num_blocks - 4, num_blocks))
#         elif mode == "four_even_intervals":
#             if num_blocks == 24:                                        # Force indices for ViT-L.
#                 return [4, 11, 17, 23]
#             return list(range(0, num_blocks, max(1, num_blocks // 4)))
        
#     @property
#     def embed_dim(self):
#         return self.backbone.embed_dim
    
#     @property
#     def patch_size(self):
#         return self.backbone.patch_size

#     def forward(self, x):
#         x = self.backbone.get_intermediate_layers(
#             x,
#             n=self.out_indices,
#             reshape=True,
#             return_class_token=True,
#         )
#         return {
#             "features": [x[i][0] for i in range(len(x))],
#             "class_tokens": [x[i][1] for i in range(len(x))],
#         }
    

# if __name__ == "__main__":

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = DinoV3Backbone(arch_name="vitb16", out_indices="four_even_intervals").to(device).eval()
#     x = torch.randn(1, 3, 224, 224).to(device)

#     with torch.no_grad():
#         features = model(x)
    
#     for i, feat in enumerate(features):
#         print(f"Feature {i}: shape {feat.shape}")