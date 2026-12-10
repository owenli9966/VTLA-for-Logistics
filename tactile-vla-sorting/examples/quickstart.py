"""Train a tiny model on synthetic data, then run receding-horizon control with temporal ensembling.

    python examples/quickstart.py
"""
import torch

from tactile_vla import Config, SyntheticTactileDataset, ChunkController
from tactile_vla.data import to_device
from tactile_vla.train import fit

cfg = Config.tiny()
train = SyntheticTactileDataset.multi(128, cfg, seed=0, sensors=(0, 1))
model = fit(cfg, train, steps=(20, 40, 10), bs=32).eval()

episode = SyntheticTactileDataset(1, cfg, seed=7)
obs = to_device(episode.batch(torch.arange(1)), "cpu")      # in a real loop: refresh obs every step
ctl = ChunkController(model, execute_every=8)
actions = torch.stack([ctl.step(obs) for _ in range(24)])
print("executed actions:", tuple(actions.shape))              # (24, 14)
print("gripper command, ground truth:", obs["actions"][0, 0, [6, 13]].tolist())
print("gripper command, policy      :", actions[0, [6, 13]].tolist())
