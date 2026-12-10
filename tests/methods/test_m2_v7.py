import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.methods.m2.v7 import M2DenoiserV7, ClipDiffusionV7, objective_v7, load_v7
from src.methods.m2.v7_evaluation import PairedSamplingV7, quality_gate_v7


@pytest.fixture(autouse=True)
def threads():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def setup():
    torch.manual_seed(7)
    config = dict(speaker_dim=8, image_dim=4, hidden_dim=32, num_blocks=2,
                  time_embedding_dim=16, dropout=0., condition_dropout=.1)
    model = M2DenoiserV7(**config)
    d = ClipDiffusionV7(8, 20, 8)
    d.set_train_statistics(torch.ones(8) * 2, .5)
    return model, d, torch.randn(6, 4), torch.randn(6, 8) * .5 + 2, config


def test_velocity_identity_including_zero_snr():
    _, d, _, target, _ = setup()
    t = torch.tensor([0, 1, 6, 10, 18, 19])
    noise = torch.randn_like(target)
    noisy = d.q_sample(target, t, noise)
    velocity = d.velocity_target(target, noise, t)
    torch.testing.assert_close(d.clean_from_velocity(noisy, velocity, t), target)
    torch.testing.assert_close(noisy[-1], noise[-1])
    torch.testing.assert_close(velocity[-1], -target[-1])


def test_per_clip_objective_is_not_replaced_by_prototype():
    model, d, images, clips, _ = setup()
    keys = [str(i) for i in range(6)]
    options = dict(lambda_identity=0., lambda_prototype=0., lambda_contrastive=0., lambda_rank=0.)
    torch.manual_seed(42)
    a = objective_v7(model, d, images, clips, clips.mean(0).expand_as(clips), keys, keys, **options)
    torch.manual_seed(42)
    b = objective_v7(model, d, images, clips, clips * 10, keys, keys, **options)
    torch.testing.assert_close(a["total"], b["total"], rtol=0, atol=0)
    torch.manual_seed(42)
    c = objective_v7(model, d, images, clips + 1, clips * 10, keys, keys, **options)
    assert not torch.allclose(a["per_clip_v"], c["per_clip_v"])


def test_terminal_input_contains_no_target_and_image_gradients_flow():
    model, d, images, clips, _ = setup()
    keys = [str(i) for i in range(6)]
    inputs = []
    handle = model.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach().clone()))
    torch.manual_seed(55)
    losses = objective_v7(model, d, images, clips, clips, keys, keys)
    terminal = inputs[1]
    losses["total"].backward()
    assert model.image_projection[1].weight.grad.norm() > 0
    assert all(torch.isfinite(x) for x in losses.values())
    inputs.clear()
    torch.manual_seed(55)
    objective_v7(model, d, images, clips + 10, clips - 20, keys, keys)
    torch.testing.assert_close(terminal, inputs[1], rtol=0, atol=0)
    handle.remove()


def test_every_sampling_noise_is_paired_and_null_blocks_image():
    model, d, images, clips, _ = setup()
    adapter = PairedSamplingV7(d)
    noise = torch.randn_like(clips)
    a = adapter.sample(model, images, noise, 8)
    torch.manual_seed(999)
    b = adapter.sample(model, images, noise, 8)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    small = torch.cat([adapter.sample(model, images[i:i + 2], noise[i:i + 2], 8) for i in range(0, 6, 2)])
    torch.testing.assert_close(a, small, atol=1e-5, rtol=1e-5)
    u = adapter.sample(model, images, noise, 8, force_unconditional=True)
    v = adapter.sample(model, images.flip(0), noise, 8, force_unconditional=True)
    torch.testing.assert_close(u, v, rtol=0, atol=0)
    assert not torch.allclose(a, u)
    assert not torch.allclose(a, adapter.sample(model, images, torch.randn_like(noise), 8))


def test_checkpoint_dispatch_and_incompatible_v6(tmp_path):
    from src.methods.m2.inference import load_m2
    model, d, images, clips, config = setup()
    path = tmp_path / "model.pt"
    state = dict(architecture="M2DenoiserV7", prediction_type="v", config={"model": config,
        "diffusion": dict(num_timesteps=20, sample_steps=8, eta=1.)}, model_state_dict=model.state_dict(), diffusion_state_dict=d.state_dict())
    torch.save(state, path)
    restored, rd, _ = load_m2(path, "cpu")
    noise = torch.randn_like(clips)
    torch.testing.assert_close(PairedSamplingV7(d).sample(model, images, noise, 8),
                               PairedSamplingV7(rd).sample(restored, images, noise, 8))
    state["prediction_type"] = "x0"
    torch.save(state, path)
    with pytest.raises(ValueError):
        load_v7(path)


def test_diversity_collapse_fails_gate_even_with_identity():
    summary = dict(raw_norm_mape=.01, raw_norm_relative_error_p90=.02, residual_norm_mape=.1,
                   centered_cosine=.5, shuffle_gap=.2, unconditional_gap=.2, shuffle_gap_ci95=[.1, .3],
                   unconditional_gap_ci95=[.1, .3], r1=.4, characters=100, diversity_variance_ratio_median=0.)
    thresholds = dict(max_raw_norm_mape=.1, max_raw_norm_p90=.2, max_residual_norm_mape=.25,
                      min_centered_cosine=.1, min_condition_gap=.02, min_diversity_ratio=.05, max_diversity_ratio=5.)
    assert not quality_gate_v7(summary, thresholds)["passed"]
    summary["diversity_variance_ratio_median"] = 1.
    assert quality_gate_v7(summary, thresholds)["passed"]


def test_full_evaluation_uses_clip_scale_and_consistent_per_seed_metrics():
    from src.methods.m2.v7_evaluation import evaluate_v7
    model, d, images, targets, _ = setup()
    class Data:
        def __len__(self):
            return 6
        def residual_norm_reference(self, mean):
            return np.linalg.norm(self.targets.numpy() - mean, axis=1) * 1.3
    data = Data()
    data.images, data.targets = images, targets
    data.keys = data.actors = [str(i) for i in range(6)]
    data.offsets = np.arange(0, 13, 2)
    data.clip_raw_norm_mean = targets.norm(dim=-1).numpy() * 1.2
    data.clip_variance = np.ones(6)
    data.manifest = {"train_actor_ids": ["0", "1"]}
    summary, rows, generated = evaluate_v7(model, d, data, [10, 20], steps=4)
    errors = np.abs(np.linalg.norm(generated, axis=-1) / data.clip_raw_norm_mean - 1)
    assert summary["raw_norm_mape"] == pytest.approx(errors.mean())
    assert np.mean([r["raw_norm_mape"] for r in summary["per_seed"]]) == pytest.approx(errors.mean())
    assert summary["best_of_k_qwen_cosine"] >= summary["mean_qwen_cosine"]
    assert len(rows) == 6 and summary["by_actor_seen"]["seen"]["characters"] == 2


def test_preparation_preserves_individual_clips_and_train_only_statistics(tmp_path, monkeypatch):
    from src.methods.m2 import v7_data as module
    root, output = tmp_path / "repo", tmp_path / "prepared"
    (root / "manifests").mkdir(parents=True)
    (root / "data/embeddings/qwen-spk_full").mkdir(parents=True)
    clips, values = [], []
    for char in range(6):
        for j in range(3):
            clips.append(dict(char_uid=f"g:{char}", clip_uid=f"g:{char}:{j}", exclude=False,
                              category_norm="battle" if j == 2 else "daily", is_battle_shout=False, lang="ja"))
            values.append(np.ones(2048) * (1 + char + j))
    (root / "manifests/g_clips.jsonl").write_text("\n".join(json.dumps(c) for c in clips))
    source = root / "data/embeddings/qwen-spk_full/g.npz"
    np.savez(source, keys=[c["clip_uid"] for c in clips], emb=np.asarray(values, np.float32))
    def audit_stub(root, dest):
        dest.mkdir(parents=True)
        for offset, split in enumerate(("train", "val", "test")):
            keys = [f"g:{2*offset}", f"g:{2*offset+1}"]
            np.savez(dest / f"{split}.npz", keys=keys, images=np.ones((2, 768)), actors=keys, games=["g", "g"])
        return {"excluded_audio": [], "exclusions": [], "input_sha256": {"data/embeddings/qwen-spk_full/g.npz": module.sha256(source)},
                "splits": {s: {"total": 2} for s in ("train", "val", "test")}}
    monkeypatch.setattr(module, "prepare_character_audit", audit_stub)
    manifest = module.prepare_data_v7(root, output)
    train, val = module.CharacterDataV7(output, "train"), module.CharacterDataV7(output, "val")
    actual = module.ClipTrainingDataV7(train)
    assert len(actual) == 4 and manifest["splits"]["test"]["clips"] == 4
    assert not torch.equal(actual[0][1], actual[1][1])
    torch.testing.assert_close(actual[0][2], actual[1][2])
    assert not torch.equal(actual[0][1], actual[0][2])
    mean, scale = train.train_statistics()
    assert mean.mean() == pytest.approx(2.)
    assert scale == pytest.approx(np.sqrt(.5))
    with pytest.raises(ValueError, match="Held-out"):
        val.train_statistics()
    with pytest.raises(ValueError, match="Only train"):
        module.ClipTrainingDataV7(val)
    with (output / "train_clips.npy").open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="changed"):
        module.CharacterDataV7(output, "train")
