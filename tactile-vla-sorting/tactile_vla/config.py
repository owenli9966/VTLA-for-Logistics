"""Configuration for the tactile-augmented VLA reference implementation."""
from dataclasses import dataclass, asdict

GATE_MODES = ("complement", "dual", "mean")
TACTILE_MODES = ("tokens", "concat", "none")


@dataclass
class Config:
    # --- vision tower (frozen). "tiny" = small random ViT stand-in, "siglip" = HF SigLIP (experimental) ---
    vision_backend: str = "tiny"
    siglip_name: str = "google/siglip-so400m-patch14-224"
    img_size: int = 32
    patch: int = 8
    vis_dim: int = 128
    vis_depth: int = 2
    vis_heads: int = 4
    n_views: int = 3
    # --- prefix language model (stand-in for Gemma-2B); optional LoRA ---
    d_model: int = 128
    lm_depth: int = 2
    lm_heads: int = 4
    vocab: int = 64
    instr_len: int = 32          # padded with token id 0 (masked in attention)
    lm_lora: bool = False
    lora_rank: int = 64
    lora_alpha: float = 16.0
    # --- flow-matching action expert ---
    state_dim: int = 14
    action_dim: int = 14         # 2 arms x (7-DoF end-effector delta incl. gripper)
    horizon: int = 16
    expert_depth: int = 2
    flow_steps: int = 10
    # --- tactile encoder ---
    tactile_mode: str = "tokens"   # tokens (ours) | concat (pixel-level baseline) | none
    force_len: int = 100           # 1 s window at 100 Hz
    force_ch: int = 4
    tac_dim: int = 512
    tmp_dim: int = 128
    tmp_depth: int = 4
    tmp_heads: int = 8
    n_sensor_types: int = 3
    n_sensor_tokens: int = 5
    n_tactile_tokens: int = 6
    gate_mode: str = "complement"  # complement (report Eq. 2) | dual (patent: two gates) | mean
    tau: float = 0.07
    # --- ablation switches ---
    use_spatial: bool = True
    use_temporal: bool = True
    use_align: bool = True

    def __post_init__(self):
        assert self.gate_mode in GATE_MODES, self.gate_mode
        assert self.tactile_mode in TACTILE_MODES, self.tactile_mode
        assert self.vision_backend in ("tiny", "siglip"), self.vision_backend

    @property
    def use_tactile(self) -> bool:
        """True when touch enters the prefix as tokens (the proposed design)."""
        return self.tactile_mode == "tokens"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def tiny(cls, **kw):
        """Very small config used by the unit tests."""
        base = dict(vis_dim=32, vis_depth=1, vis_heads=4, d_model=32, lm_depth=1,
                    lm_heads=4, expert_depth=1, tac_dim=64, tmp_dim=32,
                    tmp_depth=1, tmp_heads=4, instr_len=8, lora_rank=4, lora_alpha=8.0)
        base.update(kw)
        return cls(**base)
