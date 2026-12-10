import types

import pytest
import torch
import torch.nn.functional as F

from tactile_vla import (Config, TactileVLA, prefix_length, SensorPrototypes, info_nce,
                         zero_shot_classify, MixedSensorSampler, ChunkController, TemporalEnsembler,
                         SyntheticTactileDataset, NpzDataset, save_npz)
from tactile_vla.blocks import LoRALinear
from tactile_vla.data import to_device
from tactile_vla.evaluate import evaluate
from tactile_vla.train import fit, sensor_transfer


def _batch(cfg, n=4, seed=0, sensor_id=0):
    ds = SyntheticTactileDataset(n, cfg, seed=seed, sensor_id=sensor_id)
    return ds, to_device(ds.batch(torch.arange(n)), "cpu")


# ------------------------------------------------------------------ encoder
def test_temporal_stream_length_matches_report():
    assert TactileVLA(Config.tiny()).tactile.temporal.seq_len == 25      # 100 -> 50 -> 25


def test_tactile_tokens_zero_at_init():
    cfg = Config.tiny()
    m = TactileVLA(cfg).eval()
    _, b = _batch(cfg)
    out = m._tactile(b)
    assert out["tokens"].shape == (4, cfg.n_sensor_tokens + cfg.n_tactile_tokens, cfg.d_model)
    assert torch.count_nonzero(out["tokens"]) == 0
    assert out["z_tac"].shape == (4, cfg.tac_dim)


def test_gate_gets_gradient_and_tower_stays_frozen():
    cfg = Config.tiny()
    m = TactileVLA(cfg).train()
    _, b = _batch(cfg, n=8)
    loss, _ = m.loss(b)
    loss.backward()
    assert m.tactile.token_gate.grad is not None
    assert all(p.grad is None for p in m.tower.parameters())


@pytest.mark.parametrize("mode", ["complement", "dual", "mean"])
def test_gate_modes(mode):
    cfg = Config.tiny(gate_mode=mode)
    m = TactileVLA(cfg).train()
    _, b = _batch(cfg)
    out = m._tactile(b)
    assert (out["gate"] is None) == (mode == "mean")
    if mode != "mean":
        assert out["gate"].shape == (4, cfg.tac_dim) and ((out["gate"] > 0) & (out["gate"] < 1)).all()
    loss, _ = m.loss(b)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("flags", [dict(use_temporal=False), dict(use_spatial=False),
                                   dict(use_align=False), dict(tactile_mode="none"),
                                   dict(tactile_mode="concat")])
def test_variants_train_and_sample(flags):
    cfg = Config.tiny(**flags)
    m = TactileVLA(cfg).train()
    _, b = _batch(cfg)
    loss, _ = m.loss(b)
    assert torch.isfinite(loss)
    loss.backward()
    a = m.eval().act(b, steps=2)
    assert a.shape == (4, cfg.horizon, cfg.action_dim) and torch.isfinite(a).all()


def test_prefix_length_matches_report_scale():
    cfg = Config(img_size=224, patch=14, instr_len=32)    # So400m/14 @224 -> 256 tokens per view
    assert prefix_length(cfg) == 3 * 256 + 32 + 1 + 5 + 6     # 812 ~ "about 810"
    assert prefix_length(Config(img_size=224, patch=14, instr_len=32, tactile_mode="none")) == 801


def test_instruction_padding_is_masked():
    cfg = Config.tiny()
    m = TactileVLA(cfg).eval()
    _, b = _batch(cfg)
    _, pad, _ = m.encode_prefix(b)
    assert pad.shape[1] == prefix_length(cfg)
    assert int(pad.sum()) == int((b["instr"] == 0).sum())


# ------------------------------------------------------------------ losses
def test_info_nce_matches_manual_formula():
    z, v = torch.randn(8, 16), torch.randn(8, 16)
    tau = 0.07
    logits = F.normalize(z, dim=-1) @ F.normalize(v, dim=-1).t() / tau
    manual = -(F.log_softmax(logits, dim=1).diag().mean() + F.log_softmax(logits, dim=0).diag().mean())
    assert torch.allclose(info_nce(z, v, tau), manual, atol=1e-5)


def test_info_nce_prefers_matched_pairs():
    v = torch.randn(16, 32)
    assert info_nce(v, v).item() < info_nce(v, torch.randn(16, 32)).item()


def test_zero_shot_classify():
    classes = torch.eye(3)
    z = torch.tensor([[0.9, 0.1, 0.0], [0.0, 0.2, 0.8]])
    pred, sim = zero_shot_classify(z, classes)
    assert pred.tolist() == [0, 2] and sim.shape == (2, 3)


# ------------------------------------------------------------------ LoRA
def test_lora_is_identity_at_init():
    base = torch.nn.Linear(8, 8)
    lora = LoRALinear(base, rank=2, alpha=4.0)
    x = torch.randn(3, 8)
    assert torch.allclose(lora(x), base(x))


def test_lm_lora_trains_only_adapters():
    cfg = Config.tiny(lm_lora=True)
    m = TactileVLA(cfg).train()
    trainable = [n for n, p in m.lm.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    _, b = _batch(cfg)
    loss, _ = m.loss(b)
    loss.backward()
    assert any(p.grad is not None for n, p in m.lm.named_parameters() if n.endswith("lora_B"))


# ------------------------------------------------------------------ sensors & sampling
@pytest.mark.parametrize("mode", ["image", "mean"])
def test_prototype_matching(mode):
    p = SensorPrototypes(2, 8, mode=mode)
    a, c = torch.zeros(5, 3, 8, 8), torch.ones(5, 3, 8, 8)
    p.register(0, a)
    p.register(1, c)
    assert p.match(a + 0.1) == 0 and p.match(c - 0.1) == 1


def test_mixed_sampler_ratio():
    ids = torch.cat([torch.zeros(100), torch.ones(100)]).long()
    s = MixedSensorSampler(ids, batch_size=40, sigma=0.75, generator=torch.Generator().manual_seed(0))
    for _ in range(20):
        idx = s.sample()
        n1 = int((ids[idx] == 1).sum())
        assert max(n1, 40 - n1) == 30 and len(idx) == 40


def test_multi_sensor_dataset_ids():
    ds = SyntheticTactileDataset.multi(8, Config.tiny(), seed=0, sensors=(0, 1))
    assert len(ds) == 16 and ds.tensors["sensor_id"].tolist() == [0] * 8 + [1] * 8


# ------------------------------------------------------------------ execution
def test_temporal_ensembler_weights():
    ens = TemporalEnsembler(horizon=4, k=0.5)
    ens.add_chunk(0, torch.tensor([[0.0], [1.0], [2.0], [3.0]]))
    ens.add_chunk(1, torch.tensor([[10.0], [11.0], [12.0], [13.0]]))
    assert ens.get(0).item() == 0.0
    w = torch.softmax(torch.tensor([0.0, -0.5]), dim=0)       # = exp(-k i) normalised
    assert abs(ens.get(1).item() - (w[0] * 1.0 + w[1] * 10.0).item()) < 1e-5


def test_chunk_controller_covers_every_step():
    cfg = types.SimpleNamespace(horizon=16, action_dim=3)
    calls = []

    class Fake:
        def act(self, obs):
            calls.append(1)
            return torch.ones(1, 16, 3)

    fake = Fake()
    fake.cfg = cfg
    ctl = ChunkController(fake, execute_every=8)
    outs = [ctl.step({}) for _ in range(40)]
    assert len(outs) == 40 and len(calls) == 5 and all(torch.allclose(o, torch.ones(3)) for o in outs)


# ------------------------------------------------------------------ data & training
def test_npz_roundtrip(tmp_path):
    ds = SyntheticTactileDataset(6, Config.tiny(), seed=1)
    path = str(tmp_path / "d.npz")
    save_npz(ds, path)
    back = NpzDataset(path)
    assert set(back.tensors) == set(ds.tensors)
    assert torch.allclose(back.tensors["force"], ds.tensors["force"])


def test_three_stage_training_and_sensor_transfer():
    cfg = Config.tiny()
    tr = SyntheticTactileDataset.multi(48, cfg, seed=0, sensors=(0, 1))
    va = SyntheticTactileDataset.multi(16, cfg, seed=100, sensors=(0, 1))
    model = fit(cfg, tr, steps=(3, 3, 2), bs=16)
    res = evaluate(model, va, bs=32, flow_steps=2)
    assert all(torch.isfinite(torch.tensor(float(v))) for v in res.values())
    tr_res = sensor_transfer(model, cfg, 32, 5, "cpu")
    assert tr_res["matched_sensor_id"] in (0, 1)
    assert torch.isfinite(torch.tensor(tr_res["matched"]["action_mse"]))
