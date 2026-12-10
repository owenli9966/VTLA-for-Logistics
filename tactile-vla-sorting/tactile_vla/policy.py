"""Tactile-augmented VLA: frozen vision tower + prefix LM + flow-matching action expert."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .align import info_nce
from .blocks import Block, PrefixLM, apply_lora
from .config import Config
from .encoder import TactileEncoder, build_tower, freeze


def prefix_length(cfg: Config) -> int:
    """#tokens in the prefix: views*patches + instruction + proprioception (+ sensor + tactile tokens)."""
    n = cfg.n_views * (cfg.img_size // cfg.patch) ** 2 + cfg.instr_len + 1
    if cfg.use_tactile:
        n += cfg.n_tactile_tokens + (cfg.n_sensor_tokens if cfg.use_spatial else 0)
    return n


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t[:, None] * 1000.0 * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class ActionExpert(nn.Module):
    """Predicts the rectified-flow velocity field of an action chunk, cross-attending to the prefix."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.d = d
        self.in_proj = nn.Linear(cfg.action_dim, d)
        self.pos = nn.Parameter(torch.randn(1, cfg.horizon, d) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, cfg.lm_heads, cross=True) for _ in range(cfg.expert_depth)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.action_dim)

    def forward(self, a_t, t, memory, mem_pad=None):
        x = self.in_proj(a_t) + self.pos + self.time_mlp(sinusoidal(t, self.d)).unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, ctx=memory, ctx_pad=mem_pad)
        return self.out(self.norm(x))


class TactileVLA(nn.Module):
    """
    batch keys:
      images (B,V,3,H,W) | instr (B,L) long, 0 = pad | state (B,A) | actions (B,Hor,A)
      tactile_img (B,3,H,W) | force (B,T,C) | sensor_id (B,) long | slip (B,) float
      obj_img (B,3,H,W)   -- image of the touched object (target of the alignment loss)
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tower = freeze(build_tower(cfg))               # may update cfg.vis_dim (SigLIP)
        if cfg.tactile_mode == "concat":                     # pixel-level baseline: RGB ++ tactile
            assert cfg.n_views >= 2
            self.tower_cat = freeze(build_tower(cfg, in_chans=6))
        self.vis_proj = nn.Linear(cfg.vis_dim, cfg.d_model)
        self.view_emb = nn.Parameter(torch.zeros(cfg.n_views, 1, cfg.d_model))
        self.text_emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.text_pos = nn.Parameter(torch.zeros(1, cfg.instr_len, cfg.d_model))
        self.state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        if cfg.use_tactile:
            self.tactile = TactileEncoder(cfg)
            self.align_head = nn.Linear(cfg.tac_dim, cfg.vis_dim)
        self.lm = PrefixLM(cfg.d_model, cfg.lm_depth, cfg.lm_heads)
        if cfg.lm_lora:
            apply_lora(self.lm, cfg.lora_rank, cfg.lora_alpha)
        self.expert = ActionExpert(cfg)

    def train(self, mode: bool = True):
        super().train(mode)
        self.tower.eval()                                   # frozen towers stay deterministic
        if hasattr(self, "tower_cat"):
            self.tower_cat.eval()
        return self

    # ------------------------------------------------------------------ encoding
    def _tactile(self, batch):
        return self.tactile(batch["tactile_img"], batch["force"], batch["sensor_id"], self.tower)

    @torch.no_grad()
    def vision_embedding(self, img):
        return self.tower(img).mean(dim=1)                  # (B, vis_dim): target of the alignment

    @torch.no_grad()
    def _vision_tokens(self, batch):
        imgs = batch["images"]
        b, v = imgs.shape[:2]
        vd = self.cfg.vis_dim
        if self.cfg.tactile_mode == "concat":
            first = self.tower_cat(torch.cat([imgs[:, 0], batch["tactile_img"]], dim=1)).unsqueeze(1)
            rest = self.tower(imgs[:, 1:].flatten(0, 1)).reshape(b, v - 1, -1, vd)
            return torch.cat([first, rest], dim=1)
        return self.tower(imgs.flatten(0, 1)).reshape(b, v, -1, vd)

    def encode_prefix(self, batch):
        cfg = self.cfg
        b = batch["state"].shape[0]
        tok = self.vis_proj(self._vision_tokens(batch)) + self.view_emb      # (B,V,N,d)
        vis = tok.reshape(b, -1, cfg.d_model)
        instr = batch["instr"]
        parts = [vis, self.text_emb(instr) + self.text_pos,
                 self.state_proj(batch["state"]).unsqueeze(1)]
        pads = [torch.zeros(b, vis.shape[1], dtype=torch.bool, device=vis.device),
                instr == 0,
                torch.zeros(b, 1, dtype=torch.bool, device=vis.device)]
        aux = {}
        if cfg.use_tactile:
            aux = self._tactile(batch)
            parts.append(aux["tokens"])
            pads.append(torch.zeros(b, aux["tokens"].shape[1], dtype=torch.bool, device=vis.device))
        pad = torch.cat(pads, dim=1)
        return self.lm(torch.cat(parts, dim=1), pad), pad, aux

    # ------------------------------------------------------------------ losses
    def align_loss(self, batch):
        """Stage 1: align touch with the frozen vision embedding of the touched object."""
        out = self._tactile(batch)
        v = self.vision_embedding(batch["obj_img"])
        l_align = info_nce(self.align_head(out["z_tac"]), v, self.cfg.tau)
        l_slip = F.binary_cross_entropy_with_logits(out["slip_logit"], batch["slip"])
        return l_align + 0.05 * l_slip, {"align": l_align.item(), "slip": l_slip.item()}

    def loss(self, batch, w_align: float = 0.1, w_slip: float = 0.05):
        """L = L_act + lambda1 * L_align + lambda2 * L_slip   (report Sec. 4.5, lambda = 0.1, 0.05)."""
        prefix, pad, aux = self.encode_prefix(batch)
        a1 = batch["actions"]
        a0 = torch.randn_like(a1)                                         # noise
        t = torch.rand(a1.shape[0], device=a1.device)                     # t ~ U[0,1]
        at = (1 - t)[:, None, None] * a0 + t[:, None, None] * a1          # a_t = (1-t) a0 + t a1
        l_act = F.mse_loss(self.expert(at, t, prefix, pad), a1 - a0)      # Eq. (4)
        total, logs = l_act, {"act": l_act.item()}
        if self.cfg.use_tactile:
            if self.cfg.use_align and w_align > 0:
                v = self.vision_embedding(batch["obj_img"])
                l_al = info_nce(self.align_head(aux["z_tac"]), v, self.cfg.tau)
                total = total + w_align * l_al
                logs["align"] = l_al.item()
            if w_slip > 0:
                l_sl = F.binary_cross_entropy_with_logits(aux["slip_logit"], batch["slip"])
                total = total + w_slip * l_sl
                logs["slip"] = l_sl.item()
        return total, logs

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def act(self, batch, steps=None, generator=None):
        """Euler integration of the velocity field from noise (t=0) to an action chunk (t=1)."""
        steps = steps or self.cfg.flow_steps
        prefix, pad, _ = self.encode_prefix(batch)
        b, dev = prefix.shape[0], prefix.device
        a = torch.randn(b, self.cfg.horizon, self.cfg.action_dim, device=dev, generator=generator)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((b,), i * dt, device=dev)
            a = a + dt * self.expert(a, t, prefix, pad)
        return a
