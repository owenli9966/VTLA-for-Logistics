"""Datasets: a synthetic visuo-tactile testbed and an .npz loader for real data.

Synthetic world. A hidden material m in {0..K-1} determines the tactile texture and force level
(visible to touch), the object colour only through m // 2 (vision is *ambiguous* between
m = 2k and 2k+1) and the gripper command level. A slip event (50% of episodes) adds a
high-frequency burst and a rising shear/normal ratio to the last 30 force samples and raises the
required gripper command. Arm joints interpolate toward an instruction-defined goal. A tactile-free
policy therefore has irreducible error on the gripper dimensions. Four virtual gel sensors differ
in gain/offset (a calibration shift), so cross-sensor behaviour can be tested.

This is a unit-test-grade testbed for the code path, not a stand-in for real parcels.
"""
import math
import numpy as np
import torch

GRIPPER_DIMS = (6, 13)
N_GOALS = 8
N_SENSORS = 4


class TensorDataset:
    """Dict-of-tensors dataset. `batch(idx)` returns the rows `idx` of every tensor."""

    def __init__(self, tensors=None):
        self.tensors = tensors or {}

    def __len__(self):
        return self.tensors["state"].shape[0]

    def batch(self, idx):
        return {k: v[idx] for k, v in self.tensors.items()}


def concat_datasets(dss):
    keys = dss[0].tensors.keys()
    return TensorDataset({k: torch.cat([d.tensors[k] for d in dss]) for k in keys})


def save_npz(ds: TensorDataset, path: str):
    np.savez_compressed(path, **{k: v.numpy() for k, v in ds.tensors.items()})


class NpzDataset(TensorDataset):
    """Load real data stored as .npz with the keys documented in the README."""

    def __init__(self, path: str):
        with np.load(path) as f:
            super().__init__({k: torch.from_numpy(f[k]) for k in f.files})


def _world(cfg, n_materials):
    g = torch.Generator().manual_seed(12345)           # fixed across all splits
    return {
        "goals": torch.randn(N_GOALS, cfg.action_dim, generator=g) * 0.8,
        "freq": 2.0 + 2.0 * torch.arange(n_materials).float(),
        "theta": torch.rand(n_materials, generator=g) * math.pi,
        "fz": torch.linspace(-1.0, 1.0, n_materials),
        "grip": torch.linspace(-0.6, 0.6, n_materials)[torch.randperm(n_materials, generator=g)],
        "color": torch.randn(n_materials // 2 + 1, 3, generator=g),
        # sensor 2 is a "new" gel close to sensor 1; sensor 3 is far from the others
        "sensor_gain": torch.tensor([[1.0, 1.0, 1.0], [0.6, 0.8, 1.2], [0.7, 0.85, 1.1], [0.3, 0.5, 1.6]]),
        "sensor_off": torch.tensor([[0.0, 0.0, 0.0], [0.3, -0.2, 0.1], [0.25, -0.15, 0.05], [-0.4, 0.3, -0.2]]),
    }


class SyntheticTactileDataset(TensorDataset):
    def __init__(self, n, cfg, seed=0, n_materials=4, sensor_id=0):
        super().__init__()
        assert 0 <= sensor_id < min(N_SENSORS, cfg.n_sensor_types), "sensor_id out of range"
        g = torch.Generator().manual_seed(seed)
        w = _world(cfg, n_materials)
        size, T, A, H = cfg.img_size, cfg.force_len, cfg.action_dim, cfg.horizon
        m = torch.randint(0, n_materials, (n,), generator=g)
        slip = (torch.rand(n, generator=g) < 0.5).float()
        goal_id = torch.randint(0, N_GOALS, (n,), generator=g)
        state = torch.randn(n, A, generator=g) * 0.5

        goal = w["goals"][goal_id]                       # joints interpolate to the goal
        ramp = (torch.arange(1, H + 1).float() / H)[None, :, None]
        actions = state[:, None, :] + (goal - state)[:, None, :] * ramp
        grip = w["grip"][m] + 0.8 * slip                 # gripper dims depend on (material, slip)
        for d in GRIPPER_DIMS:
            actions[:, :, d] = grip[:, None]
        actions = actions + 0.01 * torch.randn(actions.shape, generator=g)

        lin = torch.linspace(0, 1, size)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        th, fr = w["theta"][m][:, None, None], w["freq"][m][:, None, None]
        phase = torch.rand(n, 1, 1, generator=g) * 2 * math.pi
        pat = torch.sin(2 * math.pi * fr * (xx * th.cos() + yy * th.sin()) + phase)
        gain = w["sensor_gain"][sensor_id][None, :, None, None]
        off = w["sensor_off"][sensor_id][None, :, None, None]
        tactile = pat[:, None] * gain + off + 0.3 * torch.randn(n, 3, size, size, generator=g)
        obj = w["color"][m // 2][:, :, None, None].expand(n, 3, size, size)
        obj_img = obj + 0.3 * torch.randn(n, 3, size, size, generator=g)
        views = obj[:, None] + 0.3 * torch.randn(n, cfg.n_views, 3, size, size, generator=g)

        force = 0.05 * torch.randn(n, T, cfg.force_ch, generator=g)   # [Fx, Fy, Fz, shear/normal]
        force[:, :, 2] += w["fz"][m][:, None]
        ramp_t = torch.clamp((torch.arange(T).float() - (T - 30)) / 30.0, min=0.0)[None]
        burst = torch.sin(2 * math.pi * 0.3 * torch.arange(T).float())[None] * ramp_t
        force[:, :, 0] += slip[:, None] * 0.5 * burst
        force[:, :, 3] += 0.2 + slip[:, None] * 0.8 * ramp_t

        instr = torch.zeros(n, cfg.instr_len, dtype=torch.long)       # 0 = padding
        instr[:, 0] = goal_id + 1
        self.tensors = {
            "images": views, "instr": instr, "state": state, "actions": actions,
            "tactile_img": tactile, "force": force,
            "sensor_id": torch.full((n,), sensor_id, dtype=torch.long),
            "slip": slip, "obj_img": obj_img, "material": m, "object_class": m // 2,
        }

    @staticmethod
    def multi(n_per_sensor, cfg, seed=0, sensors=(0, 1)):
        """Merged multi-sensor dataset (rows carry their own sensor_id)."""
        return concat_datasets([SyntheticTactileDataset(n_per_sensor, cfg, seed=seed + 1000 * s, sensor_id=s)
                                for s in sensors])


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}
