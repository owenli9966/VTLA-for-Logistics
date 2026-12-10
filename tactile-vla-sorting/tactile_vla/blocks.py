"""Transformer blocks with explicit q/k/v/o and fc1/fc2 linears (so LoRA can target them)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.h = heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x, ctx=None, ctx_pad=None):
        """x: (B,T,D). ctx: (B,S,D) or None for self-attention. ctx_pad: (B,S) bool, True = padding."""
        ctx = x if ctx is None else ctx
        b, t, d = x.shape
        s, h = ctx.shape[1], self.h
        q = self.q(x).view(b, t, h, d // h).transpose(1, 2)
        k = self.k(ctx).view(b, s, h, d // h).transpose(1, 2)
        v = self.v(ctx).view(b, s, h, d // h).transpose(1, 2)
        mask = None if ctx_pad is None else (~ctx_pad)[:, None, None, :]   # True = may attend
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(out.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    """Pre-norm block: self-attention [+ cross-attention] + GELU MLP."""

    def __init__(self, dim, heads, cross=False, mlp_ratio=4):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.nx = nn.LayerNorm(dim) if cross else None
        self.xattn = Attention(dim, heads) if cross else None
        self.n2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x, pad=None, ctx=None, ctx_pad=None):
        x = x + self.attn(self.n1(x), ctx_pad=pad)
        if self.xattn is not None and ctx is not None:
            x = x + self.xattn(self.nx(x), ctx=ctx, ctx_pad=ctx_pad)
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class PrefixLM(nn.Module):
    """Stand-in for the language model that reads the multimodal prefix."""

    def __init__(self, dim, depth, heads):
        super().__init__()
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, pad=None):
        for blk in self.blocks:
            x = blk(x, pad=pad)
        return self.norm(x)


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen and B initialised to zero."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


LORA_TARGETS = ("q", "k", "v", "o", "fc1", "fc2")


def _wrap(module, rank, alpha, targets):
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, rank, alpha))
            n += 1
        else:
            n += _wrap(child, rank, alpha, targets)
    return n


def apply_lora(module: nn.Module, rank: int, alpha: float, targets=LORA_TARGETS) -> int:
    """Freeze every parameter of `module`, then wrap target linears with LoRA. Returns #wrapped."""
    for p in module.parameters():
        p.requires_grad_(False)
    return _wrap(module, rank, alpha, targets)
