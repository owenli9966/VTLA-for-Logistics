"""Three-stage training (report Sec. 4.5):

  1. align  : touch -> frozen vision embedding (InfoNCE), mixed-sensor batches (sigma = 0.75)
  2. clone  : behaviour cloning, L = L_act + 0.1 L_align + 0.05 L_slip
  3. slip   : co-fine-tune temporal stream + action expert on slip episodes, lr = 0.2 x stage-2 lr

AdamW, weight decay 0.05, linear warm-up (3.2% of steps, as 2k/62k) then cosine decay, separate lr
for LoRA parameters (0.1 x). Step counts here are toy-sized; the paper uses 40k / 62k / 16k.

    python -m tactile_vla.train --out runs/demo --quick
"""
import argparse
import json
import math
import os
import time

import torch

from .config import Config
from .data import SyntheticTactileDataset, to_device
from .evaluate import evaluate
from .sampling import MixedSensorSampler
from .policy import TactileVLA


def get_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _uniform(pool, bs, gen):
    while True:
        perm = pool[torch.randperm(len(pool), generator=gen)]
        for i in range(0, len(perm) - bs + 1, bs):
            yield perm[i:i + bs]


def _named(model, prefixes):
    return [(n, p) for n, p in model.named_parameters() if n.startswith(prefixes)]


def _schedule(opt, total, warmup):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _run_stage(tag, model, ds, it, steps, lr, lr_lora, loss_fn, named, device,
               warmup_frac=0.032, wd=0.05, log_every=50):
    named = [(n, p) for n, p in named if p.requires_grad]
    if steps <= 0 or not named:
        print(f"[{tag}] skipped")
        return
    lora = [p for n, p in named if "lora_" in n]
    rest = [p for n, p in named if "lora_" not in n]
    groups = ([{"params": rest, "lr": lr}] if rest else []) + ([{"params": lora, "lr": lr_lora}] if lora else [])
    opt = torch.optim.AdamW(groups, weight_decay=wd)
    sched = _schedule(opt, steps, max(1, int(warmup_frac * steps)))
    clip = [p for _, p in named]
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        batch = to_device(ds.batch(next(it)), device)
        loss, logs = loss_fn(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(clip, 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            msg = " ".join(f"{k}={v:.4f}" for k, v in logs.items())
            print(f"[{tag}] step {step}/{steps} {msg} ({time.time() - t0:.0f}s)")


def register_sensors(model, ds):
    """Fill the sensor prototypes (mean tactile image per training sensor)."""
    ids = ds.tensors["sensor_id"]
    for s in ids.unique().tolist():
        model.tactile.protos.register(int(s), ds.tensors["tactile_img"][ids == s].to(model.tactile.protos.protos.device))


def fit(cfg, train_ds, steps=(300, 600, 150), bs=64, lr=3e-4, lora_lr_mult=0.1, sigma=0.75,
        lam_align=0.1, lam_slip=0.05, seed=0, device="cpu"):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TactileVLA(cfg).to(device)
    n = len(train_ds)
    all_idx = torch.arange(n)
    s1, s2, s3 = steps
    lr_lora = lr * lora_lr_mult

    if cfg.use_tactile and cfg.use_align:                                   # stage 1
        sampler = iter(MixedSensorSampler(train_ds.tensors["sensor_id"], bs, sigma, gen))
        _run_stage("stage1-align", model, train_ds, sampler, s1, lr, lr_lora, model.align_loss,
                   _named(model, ("tactile.", "align_head.")), device)

    la = lam_align if (cfg.use_tactile and cfg.use_align) else 0.0         # stage 2
    _run_stage("stage2-clone", model, train_ds, _uniform(all_idx, bs, gen), s2, lr, lr_lora,
               lambda b: model.loss(b, la, lam_slip), list(model.named_parameters()), device)

    slip_idx = (train_ds.tensors["slip"] > 0.5).nonzero().squeeze(1)       # stage 3
    if len(slip_idx) >= bs:
        prefixes = ("expert.",) + (("tactile.temporal.",) if cfg.use_tactile and model.tactile.temporal is not None else ())
        _run_stage("stage3-slip", model, train_ds, _uniform(slip_idx, bs, gen), s3, lr * 0.2, lr_lora * 0.2,
                   lambda b: model.loss(b, la, lam_slip), _named(model, prefixes), device)
    if cfg.use_tactile:
        register_sensors(model, train_ds)
    return model


def sensor_transfer(model, cfg, n, seed, device, heldout=2):
    """Zero-shot swap to an unseen gel: without matching (untrained token) vs nearest-prototype matching."""
    new = SyntheticTactileDataset(n, cfg, seed=seed, sensor_id=heldout)
    res = {"unmatched": evaluate(model, new, device)}
    matched = model.tactile.protos.match(new.tensors["tactile_img"][:64].to(device))
    new.tensors["sensor_id"].fill_(matched)
    res["matched"] = evaluate(model, new, device)
    res["matched_sensor_id"] = matched
    return res


def build_cfg(args):
    return Config(tactile_mode=args.tactile_mode, gate_mode=args.gate_mode,
                  use_spatial=not args.temporal_only, use_temporal=not args.spatial_only,
                  use_align=not args.no_align, lm_lora=args.lora)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-train", type=int, default=2048, help="episodes per training sensor")
    ap.add_argument("--n-val", type=int, default=256, help="episodes per sensor in validation")
    ap.add_argument("--sensors", type=int, nargs="+", default=[0, 1], help="training sensors")
    ap.add_argument("--heldout", type=int, default=2, help="unseen sensor for the transfer test")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--sigma", type=float, default=0.75)
    ap.add_argument("--stage1-steps", type=int, default=300)
    ap.add_argument("--stage2-steps", type=int, default=600)
    ap.add_argument("--stage3-steps", type=int, default=150)
    ap.add_argument("--quick", action="store_true", help="tiny run for a smoke test")
    ap.add_argument("--tactile-mode", default="tokens", choices=["tokens", "concat", "none"])
    ap.add_argument("--gate-mode", default="complement", choices=["complement", "dual", "mean"])
    ap.add_argument("--spatial-only", action="store_true")
    ap.add_argument("--temporal-only", action="store_true")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--lora", action="store_true", help="LoRA on the prefix LM (base frozen)")
    args = ap.parse_args()
    if args.quick:
        args.n_train, args.n_val = 128, 64
        args.stage1_steps, args.stage2_steps, args.stage3_steps = 20, 40, 10

    device = get_device(args.device)
    cfg = build_cfg(args)
    train_ds = SyntheticTactileDataset.multi(args.n_train, cfg, seed=args.seed, sensors=tuple(args.sensors))
    val_ds = SyntheticTactileDataset.multi(args.n_val, cfg, seed=args.seed + 100, sensors=tuple(args.sensors))
    model = fit(cfg, train_ds, (args.stage1_steps, args.stage2_steps, args.stage3_steps), args.bs, args.lr,
                sigma=args.sigma, seed=args.seed, device=device)

    metrics = {"val": evaluate(model, val_ds, device)}
    if cfg.use_tactile:
        metrics["sensor_transfer"] = sensor_transfer(model, cfg, args.n_val, args.seed + 200, device, args.heldout)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"cfg": cfg.to_dict(), "state_dict": model.state_dict()}, os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    model = TactileVLA(Config(**ck["cfg"])).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval()


if __name__ == "__main__":
    main()
