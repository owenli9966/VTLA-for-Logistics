"""Optional pretrained backbones. EXPERIMENTAL: not exercised by CI (needs `transformers` + weights).

SigLIPTower exposes the same interface as encoder.ImageTower:
    forward(img, prefix=None) -> patch tokens (B, N, dim), prefix tokens (sensor tokens) are
    concatenated after the position embeddings, as in report Eq. (1).
Inputs must be normalised with SigLIP statistics (mean 0.5, std 0.5) at the model's native resolution.
"""
import torch
import torch.nn as nn


class SigLIPTower(nn.Module):
    def __init__(self, name: str = "google/siglip-so400m-patch14-224"):
        super().__init__()
        try:
            from transformers import SiglipVisionModel
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install transformers to use vision_backend='siglip'") from e
        self.vm = SiglipVisionModel.from_pretrained(name).vision_model
        cfg = self.vm.config
        self.dim = cfg.hidden_size
        self.n_patches = (cfg.image_size // cfg.patch_size) ** 2

    def forward(self, img, prefix=None):
        x = self.vm.embeddings(img)                       # patch + position embeddings
        k = 0
        if prefix is not None:
            k = prefix.shape[1]
            x = torch.cat([prefix.to(x.dtype), x], dim=1)
        x = self.vm.encoder(inputs_embeds=x).last_hidden_state
        x = self.vm.post_layernorm(x)
        return x[:, k:]
