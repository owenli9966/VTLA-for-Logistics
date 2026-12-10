# tactile-vla-sorting

Reference implementation of a **tactile-augmented vision-language-action (VLA) policy** for
parcel sorting: a sensor-disentangled spatiotemporal tactile encoder (SDE), contrastive alignment
of touch to a frozen vision embedding space, and a flow-matching action expert that reads the
tactile tokens as part of its prefix. It follows the equations of the accompanying CS230 report
and the technical-disclosure document, and it ships a synthetic visuo-tactile testbed so that every
code path runs on a laptop CPU with no downloads and no hardware.

> **Scope, please read.**
> * This repository contains the *method* in small PyTorch. It does **not** include the real
>   teleoperation dataset, robot drivers, trained weights, or the 2.5B-parameter SigLIP + Gemma
>   configuration.
> * Running it does **not** reproduce any real-robot figure (success rate, parcels/hour) from the
>   report. Those come from the author's own cell and logs. Numbers printed here are imitation
>   errors on synthetic data and only show that the code trains.
> * The sensor-specific tokens and the alignment of touch to a pretrained image-embedding space were
>   introduced by **UniTouch** (Yang et al., CVPR 2024, arXiv:2401.18084). This repository adapts
>   those ideas to a VLA policy with a temporal force stream, and credits that work. See
>   `docs/PAPER_NOTES.md`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                       # CPU wheel: pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e . pytest
```

## Quick start

```bash
pytest -q                                              # unit tests
python examples/quickstart.py                          # train a tiny model, run receding-horizon control
python -m tactile_vla.train --quick --out runs/smoke   # smoke test of the 3-stage pipeline (~1 min CPU)
python -m tactile_vla.train --out runs/demo            # small full run
python -m tactile_vla.ablate --out runs/ablation       # ablation grid, 3 seeds -> ablation.csv / ablation.md
python -m tactile_vla.benchmark                        # parameter count, prefix length, act() latency
```

`metrics.json` reports, on held-out synthetic episodes: `action_mse` and `gripper_mse` (the gripper
dimensions depend on touch by construction), `slip_acc`, `gate_spatial_{slip,noslip}` (mean weight
the gate gives to the spatial stream), `align_cls_acc` (touch embeddings classified against
class-mean *vision* embeddings; only meaningful for variants trained with alignment), and
`sensor_transfer` (an unseen gel, with and without nearest-prototype matching).

## What is implemented (method → file)

| Component | Where |
|---|---|
| Frozen vision tower shared by RGB and touch; sensor tokens prepended to the patch tokens, Eq. (1) | `encoder.ImageTower`, `encoder.SpatialStream` |
| Force/torque stream: 2×(Conv1D k5 s2 + BN + ReLU) → 100×4 → 25×128, 4-layer Transformer | `encoder.TemporalStream` |
| Projectors Linear + LayerNorm + ReLU | `encoder.projector` |
| Gated fusion: `complement` (report Eq. 2), `dual` (two gates, patent), `mean` (ablation) | `encoder.TactileEncoder`, `Config.gate_mode` |
| Adapter + zero-initialised scalar gate → tactile and sensor tokens in the prefix | `encoder.TactileEncoder.token_gate` |
| Bidirectional InfoNCE, `L = L_T→V + L_V→T`, τ = 0.07, Eq. (3) | `align.info_nce` |
| Zero-shot classification against text/class embeddings | `align.zero_shot_classify` |
| Mixed-batch sampling across sensors (σ = 0.75, `p_n ∝ |D_n|`) | `sampling.MixedSensorSampler` |
| Nearest-prototype identification of an unseen sensor (ℓ1) | `encoder.SensorPrototypes` |
| Prefix LM with padding mask, optional LoRA (r = 64, α = 16) | `blocks.PrefixLM`, `blocks.apply_lora` |
| Rectified-flow loss, Eq. (4), Euler sampling (10 steps) | `policy.TactileVLA.loss / act` |
| `L = L_act + 0.1 L_align + 0.05 L_slip` with auxiliary slip head | `policy.TactileVLA.loss` |
| Stage 1 align → stage 2 clone → stage 3 slip co-fine-tune; AdamW, wd 0.05, warm-up + cosine, LoRA lr ×0.1, stage-3 lr ×0.2 | `train.fit` |
| Receding horizon: H = 16, execute 8, temporal ensembling | `inference.ChunkController` |
| Baselines/ablations: no touch, pixel-level concatenation (RGB ++ tactile), single streams, mean fusion, no alignment, two gates | `Config`, `ablate.py` |
| Optional SigLIP tower from Hugging Face (**experimental, not covered by CI**) | `backbones.SigLIPTower` |

Prefix size at paper scale (3 views × 256 tokens, 32 instruction tokens, 1 proprioception token,
6 tactile + 5 sensor tokens) is 812, checked in `tests/test_core.py`.

Not implemented: the Gemma-2B language model (a small trainable prefix LM stands in; swap
`policy.lm`), the 2.5B-scale training recipe, real-time drivers, Touch-LLM, touch-to-image
generation and cross-modal retrieval from the disclosure.

## Using real data

Provide a `.npz` (`tactile_vla.data.NpzDataset`) or any object with `__len__` and `batch(idx)`
returning these tensors (B = batch, H = 16 action steps, A = 14):

| key | shape | dtype |
|---|---|---|
| `images` | `(B, 3 views, 3, img, img)` | float, normalised |
| `instr` | `(B, instr_len)` | long token ids, 0 = padding (≥ 1 real token per row) |
| `state` | `(B, 14)` | float |
| `actions` | `(B, 16, 14)` | float, the commanded targets |
| `tactile_img` | `(B, 3, img, img)` | float |
| `force` | `(B, 100, 4)` | float, drift-compensated, z-scored |
| `sensor_id` | `(B,)` | long, `< Config.n_sensor_types` |
| `slip` | `(B,)` | float 0/1 |
| `obj_img` | `(B, 3, img, img)` | float, image of the touched object |
| `object_class` (optional) | `(B,)` | long, enables the `align_cls_acc` probe |

Split by SKU / physical object, never by frame. To use SigLIP, `pip install transformers`, set
`Config(vision_backend="siglip", img_size=224, patch=14)` and normalise images with mean 0.5 / std
0.5; `vis_dim` is read from the model.

## Tests and CI

`tests/test_core.py` covers shapes (100→50→25), zero-initialised gate, frozen-tower gradients, the
three gate modes, every ablation variant, the InfoNCE formula against a manual computation, LoRA,
padding masks, prototype matching, the mixed sampler ratio, temporal ensembling, `.npz` round trip,
and a 3-stage run with sensor transfer. `.github/workflows/ci.yml` runs them on Python 3.10–3.12.

## License and citation

MIT, see `LICENSE`. Please cite this repository (`CITATION.cff`) **and** UniTouch:

```
@article{yang2024unitouch,
  title   = {Binding Touch to Everything: Learning Unified Multimodal Tactile Representations},
  author  = {Yang, Fengyu and Feng, Chao and Chen, Ziyang and Park, Hyoungseob and Wang, Daniel and
             Dou, Yiming and Zeng, Ziyao and Chen, Xien and Gangopadhyay, Rit and Owens, Andrew and Wong, Alex},
  journal = {arXiv:2401.18084},
  year    = {2024}
}
```
