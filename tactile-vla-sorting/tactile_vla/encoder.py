"""Sensor-disentangled spatiotemporal tactile encoder (SDE).

spatial stream : X = [s_k^1..s_k^L, p'_1..p'_N] -> frozen vision tower -> pool -> projector -> z_s   (Eq. 1)
temporal stream: F in R^{100x4} -> Conv1D(4->64) -> Conv1D(64->128) -> 4x Transformer -> pool -> z_t
fusion         : complement: z = g*z_s + (1-g)*z_t,  g = sigmoid(W[z_s;z_t]+b)                    (Eq. 2)
                 dual      : z = g_s*z_s + g_t*z_t   (two independent gates, patent module 2(3))
                 mean      : z = (z_s + z_t)/2       (ablation)
injection      : adapter -> n_tactile tokens (+ projected sensor tokens), times a zero-init scalar gate
"""
import torch
import torch.nn as nn

from .config import Config


def freeze(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def projector(i: int, o: int) -> nn.Sequential:
    """Linear + LayerNorm + ReLU (patent module 2, spatial/temporal projectors)."""
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.ReLU())


class ImageTower(nn.Module):
    """Small ViT used as stand-in for the frozen SigLIP tower. Accepts prefix tokens."""

    def __init__(self, img_size, patch, dim, depth, heads, in_chans=3):
        super().__init__()
        assert img_size % patch == 0
        self.dim = dim
        self.n_patches = (img_size // patch) ** 2
        self.patch_embed = nn.Conv2d(in_chans, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, img, prefix=None):
        # p'_j = Linear(flatten(p_j)) + e_pos_j   (Eq. 1); prefix tokens carry no position embedding
        x = self.patch_embed(img).flatten(2).transpose(1, 2) + self.pos
        k = 0
        if prefix is not None:
            k = prefix.shape[1]
            x = torch.cat([prefix, x], dim=1)
        x = self.norm(self.blocks(x))
        return x[:, k:]


def build_tower(cfg: Config, in_chans: int = 3) -> nn.Module:
    if cfg.vision_backend == "siglip":
        assert in_chans == 3, "concat baseline is only implemented for the tiny backbone"
        from .backbones import SigLIPTower
        tower = SigLIPTower(cfg.siglip_name)
        cfg.vis_dim = tower.dim
        return tower
    return ImageTower(cfg.img_size, cfg.patch, cfg.vis_dim, cfg.vis_depth, cfg.vis_heads, in_chans)


class SpatialStream(nn.Module):
    """L learnable tokens per sensor type, prepended to the patch tokens of a frozen tower."""

    def __init__(self, cfg):
        super().__init__()
        self.sensor_tokens = nn.Parameter(
            torch.randn(cfg.n_sensor_types, cfg.n_sensor_tokens, cfg.vis_dim) * 0.02)  # N(0, 0.02)
        self.proj = projector(cfg.vis_dim, cfg.tac_dim)

    def forward(self, img, sensor_id, tower):
        s = self.sensor_tokens[sensor_id]                   # (B, L, vis_dim)
        tok = tower(img, prefix=s)                          # gradients reach s through the frozen tower
        return self.proj(tok.mean(dim=1)), s


class TemporalStream(nn.Module):
    """Conv1D(4->64,k5,s2)+BN+ReLU, Conv1D(64->tmp_dim,k5,s2)+BN+ReLU, pos-enc, Transformer, pool."""

    def __init__(self, cfg):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(cfg.force_ch, 64, 5, 2, 2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, cfg.tmp_dim, 5, 2, 2), nn.BatchNorm1d(cfg.tmp_dim), nn.ReLU())
        length = cfg.force_len
        for _ in range(2):
            length = (length + 2 * 2 - 5) // 2 + 1          # 100 -> 50 -> 25
        self.seq_len = length
        self.pos = nn.Parameter(torch.randn(1, length, cfg.tmp_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(cfg.tmp_dim, cfg.tmp_heads, cfg.tmp_dim * 4,
                                           dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, cfg.tmp_depth, enable_nested_tensor=False)
        self.proj = projector(cfg.tmp_dim, cfg.tac_dim)

    def forward(self, force):                                # force: (B, T, C)
        h = self.conv(force.transpose(1, 2)).transpose(1, 2) + self.pos   # (B, 25, tmp_dim)
        return self.proj(self.blocks(h).mean(dim=1))


class SensorPrototypes(nn.Module):
    """Zero-shot sensor identification (patent step 5): k* = argmin_k || c_new - c_k ||_1.

    mode="image": c_k is the mean tactile *image* of sensor k (report, Sec. 4.3).
    mode="mean" : c_k is the mean of per-image scalar means (literal reading of the patent formula).
    """

    def __init__(self, n_sensor_types, img_size, mode="image"):
        super().__init__()
        assert mode in ("image", "mean")
        self.mode = mode
        shape = (n_sensor_types, 3, img_size, img_size) if mode == "image" else (n_sensor_types, 1)
        self.register_buffer("protos", torch.zeros(*shape))
        self.register_buffer("filled", torch.zeros(n_sensor_types, dtype=torch.bool))

    def _proto(self, images):
        if self.mode == "image":
            return images.mean(dim=0)
        return images.flatten(1).mean(dim=1).mean(dim=0, keepdim=True)

    def register(self, sensor_id: int, images: torch.Tensor):
        self.protos[sensor_id] = self._proto(images)
        self.filled[sensor_id] = True

    def match(self, images: torch.Tensor) -> int:
        c = self._proto(images)[None]
        d = (self.protos - c).abs().flatten(1).sum(dim=1)
        d = d.masked_fill(~self.filled, float("inf"))
        return int(d.argmin().item())


class TactileEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.use_spatial or cfg.use_temporal, "need at least one tactile stream"
        self.cfg = cfg
        d = cfg.tac_dim
        self.spatial = SpatialStream(cfg) if cfg.use_spatial else None
        self.temporal = TemporalStream(cfg) if cfg.use_temporal else None
        self.both = cfg.use_spatial and cfg.use_temporal
        self.gate_s = nn.Linear(2 * d, d) if (self.both and cfg.gate_mode in ("complement", "dual")) else None
        self.gate_t = nn.Linear(2 * d, d) if (self.both and cfg.gate_mode == "dual") else None
        self.slip_head = nn.Linear(d, 1)
        self.adapter = nn.Linear(d, cfg.n_tactile_tokens * cfg.d_model)
        self.sensor_proj = nn.Linear(cfg.vis_dim, cfg.d_model) if cfg.use_spatial else None
        self.token_gate = nn.Parameter(torch.zeros(()))     # zero-initialised scalar gate
        self.protos = SensorPrototypes(cfg.n_sensor_types, cfg.img_size)

    def forward(self, img, force, sensor_id, tower):
        cfg = self.cfg
        zs = zt = sensor_tok = gate = None
        if self.spatial is not None:
            zs, sensor_tok = self.spatial(img, sensor_id, tower)
        if self.temporal is not None:
            zt = self.temporal(force)
        if self.both:
            cat = torch.cat([zs, zt], dim=-1)
            if cfg.gate_mode == "complement":
                gate = torch.sigmoid(self.gate_s(cat))
                z = gate * zs + (1.0 - gate) * zt
            elif cfg.gate_mode == "dual":
                gate = torch.sigmoid(self.gate_s(cat))
                z = gate * zs + torch.sigmoid(self.gate_t(cat)) * zt
            else:
                z = 0.5 * (zs + zt)
        else:
            z = zs if zs is not None else zt
        slip_logit = self.slip_head(zt if zt is not None else z).squeeze(-1)
        tokens = self.adapter(z).view(z.shape[0], cfg.n_tactile_tokens, cfg.d_model)
        if sensor_tok is not None:
            tokens = torch.cat([self.sensor_proj(sensor_tok), tokens], dim=1)
        return {"z_tac": z, "z_s": zs, "z_t": zt, "gate": gate, "slip_logit": slip_logit,
                "tokens": self.token_gate * tokens}
