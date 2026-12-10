"""Run the ablation grid on the synthetic testbed (mean +- std over seeds) -> CSV + Markdown.

    python -m tactile_vla.ablate --out runs/ablation --seeds 0 1 2
"""
import argparse
import csv
import os
import statistics as st

from .config import Config
from .data import SyntheticTactileDataset
from .evaluate import evaluate
from .train import fit, get_device

VARIANTS = {
    "no_touch":            dict(tactile_mode="none"),
    "concat_pixels":       dict(tactile_mode="concat"),
    "spatial_only":        dict(use_temporal=False, use_align=False),
    "temporal_only":       dict(use_spatial=False, use_align=False),
    "dual_mean":           dict(gate_mode="mean", use_align=False),
    "dual_gate_no_align":  dict(use_align=False),
    "dual_gate_align":     dict(),
    "dual_2gates_align":   dict(gate_mode="dual"),
}
SHOW = ("gripper_mse", "action_mse", "slip_acc", "align_cls_acc")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/ablation")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-train", type=int, default=2048, help="episodes per training sensor")
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--steps", type=int, nargs=3, default=[300, 600, 150])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = ap.parse_args()
    device = get_device(args.device)
    rows = []
    for name in args.variants:
        per_seed = []
        for seed in args.seeds:
            cfg = Config(**VARIANTS[name])
            tr = SyntheticTactileDataset.multi(args.n_train, cfg, seed=seed, sensors=(0, 1))
            va = SyntheticTactileDataset.multi(args.n_val, cfg, seed=seed + 100, sensors=(0, 1))
            model = fit(cfg, tr, tuple(args.steps), seed=seed, device=device)
            per_seed.append(evaluate(model, va, device))
        row = {"variant": name}
        for key in per_seed[0]:
            vals = [r[key] for r in per_seed]
            row[key + "_mean"] = st.mean(vals)
            row[key + "_std"] = st.pstdev(vals) if len(vals) > 1 else 0.0
        rows.append(row)
        print(row)
    os.makedirs(args.out, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "variant", k))
    with open(os.path.join(args.out, "ablation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "ablation.md"), "w") as f:
        f.write("| variant | " + " | ".join(SHOW) + " |\n|---|" + "---|" * len(SHOW) + "\n")
        for r in rows:
            cells = [f"{r[k + '_mean']:.4f} ± {r[k + '_std']:.4f}" if k + "_mean" in r else "-" for k in SHOW]
            f.write(f"| {r['variant']} | " + " | ".join(cells) + " |\n")
    print(f"wrote {os.path.join(args.out, 'ablation.csv')} and ablation.md")


if __name__ == "__main__":
    main()
