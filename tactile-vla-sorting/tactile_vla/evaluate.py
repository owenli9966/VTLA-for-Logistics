import torch
import torch.nn.functional as F

from .data import GRIPPER_DIMS, to_device


@torch.no_grad()
def evaluate(model, ds, device="cpu", bs=128, flow_steps=None, seed=0):
    """Offline metrics on a dataset. These are *imitation errors*, not task success rates."""
    model.eval()
    cfg = model.cfg
    gen = torch.Generator(device=device).manual_seed(seed)
    n = len(ds)
    se_all = se_grip = 0.0
    n_all = n_grip = 0
    slip_ok = 0
    gate_sum = {0: 0.0, 1: 0.0}
    gate_cnt = {0: 0, 1: 0}
    zs, vs = [], []
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n))
        batch = to_device(ds.batch(idx), device)
        pred = model.act(batch, steps=flow_steps, generator=gen)
        err = (pred - batch["actions"]) ** 2
        se_all += err.sum().item(); n_all += err.numel()
        g = err[:, :, list(GRIPPER_DIMS)]
        se_grip += g.sum().item(); n_grip += g.numel()
        if cfg.use_tactile:
            out = model._tactile(batch)
            slip_ok += ((out["slip_logit"] > 0).float() == batch["slip"]).sum().item()
            zs.append(F.normalize(model.align_head(out["z_tac"]), dim=-1))
            vs.append(model.vision_embedding(batch["obj_img"]))
            if out["gate"] is not None:
                gm = out["gate"].mean(dim=-1)
                for flag in (0, 1):
                    sel = batch["slip"] == flag
                    gate_sum[flag] += gm[sel].sum().item()
                    gate_cnt[flag] += int(sel.sum().item())
    res = {"action_mse": se_all / n_all, "gripper_mse": se_grip / n_grip}
    if cfg.use_tactile:
        res["slip_acc"] = slip_ok / n
        if gate_cnt[0] and gate_cnt[1]:
            # mean weight on the spatial stream: does the gate shift toward dynamics when slipping?
            res["gate_spatial_noslip"] = gate_sum[0] / gate_cnt[0]
            res["gate_spatial_slip"] = gate_sum[1] / gate_cnt[1]
        if "object_class" in ds.tensors:
            # Zero-shot-style probe: classify the object class by cosine similarity between aligned
            # touch embeddings and class-mean *vision* embeddings (no tactile labels used).
            z, v = torch.cat(zs), F.normalize(torch.cat(vs), dim=-1)
            cls = ds.tensors["object_class"].to(z.device)
            classes = cls.unique()
            protos = torch.stack([v[cls == c].mean(0) for c in classes])
            pred_c = classes[(z @ F.normalize(protos, dim=-1).t()).argmax(1)]
            res["align_cls_acc"] = (pred_c == cls).float().mean().item()
    return res
