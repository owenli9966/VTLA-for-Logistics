# Notes: report / disclosure ↔ code, and open issues

## Equation map

| Source | Statement | Code |
|---|---|---|
| Report Eq. (1) | `X = [s_k^1..s_k^5, p'_1..p'_N]`, `p'_j = Linear(flatten(p_j)) + e_pos_j` | `ImageTower.forward`, `SpatialStream` (sensor tokens carry no position embedding) |
| Report Sec. 4.3 | Conv1D 4→64→128 (k5, s2) with BN + ReLU → 25×128 → 4 blocks, 8 heads, d = 128 | `TemporalStream` |
| Report Eq. (2) | `g = σ(W_g[z_s; z_t] + b_g)`, `z = g⊙z_s + (1−g)⊙z_t` | `gate_mode="complement"` |
| Disclosure, module 2(3) | `g_s`, `g_t` independent, `z = g_s⊙z_s + g_t⊙z_t` | `gate_mode="dual"` |
| Report Eq. (3), disclosure step 3 | `L = L_T→V + L_V→T` (a **sum**), τ = 0.07 | `align.info_nce` |
| Report Eq. (4) | `a_t = (1−t)a_0 + t a_1`, target `a_1 − a_0` | `TactileVLA.loss` |
| Report Sec. 4.5 | `L = L_act + 0.1 L_align + 0.05 L_slip`; three stages; stage-3 lr 2e-5 (= 0.2 × 1e-4) | `train.fit` |
| Disclosure step 4 | mixed batches, σ = 0.75, `p_n = |D_n| / Σ|D_m|` | `MixedSensorSampler` |
| Disclosure step 5 / report 4.3 | `k* = argmin ‖c_new − c_k‖₁` on mean tactile images | `SensorPrototypes` |
| Report appendix | H = 16, execute 8, temporal ensembling | `ChunkController` |

## Inconsistencies found while reading (please resolve before you publish)

1. **Token count.** The report gives 196 tactile tokens (16×16 patches at 224², i.e. patch size 16)
   but also uses "SigLIP-So400m" and 256 tokens per RGB view. So400m is a patch-14 model (16×16 =
   256 tokens at 224²). Use one geometry throughout.
2. **Feature width.** The report pools to `f_s ∈ R^1024` yet projects the adapter to the So400m
   hidden size 1152 (which would also be the pooled width). The disclosure uses 1024 (ImageBind
   ViT-H) for the final embedding and 512 for `z`. `vis_dim` is configurable here.
3. **Gate.** Report: one complementary gate. Disclosure: two independent gates. Both are
   implemented; say which one the experiments used.
4. **Sensor-token insertion.** Report Eq. (1): tokens are prepended after patch + position
   embedding. Disclosure: inserted after patch embedding and *before* position embedding. This
   repository follows the report.
5. **"Exactly the tactile-free policy".** Zero-valued tokens still take part in attention, so
   training starts *close to*, not bit-identical with, the tactile-free policy.
6. **Prefix size.** "≈ 810" tokens: 3×256 + 32 + 1 + 6 = 807, or 812 with the five sensor tokens.
7. **Dataset size.** The report text says 990 SKUs in Sec. 3 and 1,100 SKUs in Sec. 5.4.
8. **Attribution (important).** UniTouch (CVPR 2024, arXiv:2401.18084) already proposes
   learnable sensor-specific tokens for training on heterogeneous tactile sensors and the alignment
   of touch embeddings to a pretrained image-embedding space. The report does not cite it, and the
   disclosure states that UniTouch does not use sensor tokens, which conflicts with the paper's
   abstract. Cite it, describe your contribution as the *combination* (temporal force stream, gated
   fusion, token injection into a flow-matching VLA, closed-loop evaluation), and have the patent
   claims reviewed by a patent attorney against the UniTouch paper. The results tables in the
   disclosure (cross-sensor material accuracy, zero-shot numbers) should only be presented as your own
   if they come from your own experiments.
