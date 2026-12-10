"""Parameter counts, prefix length and inference latency of act() on your hardware.

    python -m tactile_vla.benchmark --iters 50
"""
import argparse
import time

import torch

from .config import Config
from .data import SyntheticTactileDataset, to_device
from .policy import TactileVLA, prefix_length


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    cfg = Config()
    model = TactileVLA(cfg).to(device).eval()
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params: {total / 1e6:.2f}M total, {train / 1e6:.2f}M trainable | prefix tokens: {prefix_length(cfg)}")
    ds = SyntheticTactileDataset(args.batch, cfg, seed=0)
    batch = to_device(ds.batch(torch.arange(args.batch)), device)
    times = []
    for i in range(args.warmup + args.iters):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.act(batch)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= args.warmup:
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    print(f"act() latency over {len(times)} runs ({cfg.flow_steps} flow steps, batch {args.batch}, {device}): "
          f"P50 {times[len(times) // 2]:.1f} ms, P95 {times[int(0.95 * (len(times) - 1))]:.1f} ms")


if __name__ == "__main__":
    main()
