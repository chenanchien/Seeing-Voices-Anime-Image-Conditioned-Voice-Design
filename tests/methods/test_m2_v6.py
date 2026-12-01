from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.methods.m2.v6 import M2DenoiserV6, PrototypeDiffusionV6, negative_mask, objective_v6, load_v6
from src.methods.m2.v6_evaluation import evaluate_v6, quality_gate, derangement


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def components():
    torch.manual_seed(23)
    config = dict(speaker_dim=8, image_dim=4, hidden_dim=32, num_blocks=2,
                  time_embedding_dim=16, dropout=0.0, condition_dropout=.1)
    model = M2DenoiserV6(**config)
    diffusion = PrototypeDiffusionV6(8, 20, 10)
    images = torch.randn(12, 4)
    targets = 2 + images @ torch.randn(4, 8) * .3
    diffusion.fit_statistics(targets)
    return model, diffusion, images, targets, config


def test_zero_terminal_snr_and_oracle_ddim():
    model, diffusion, images, target, _ = components()
    terminal = torch.full((12,), 19, dtype=torch.long)
    noise = torch.randn_like(target)
    assert diffusion.alphas_cumprod[-1] == 0
    assert torch.equal(diffusion.q_sample(target, terminal, noise), noise)
    class Oracle(torch.nn.Module):
        image_dim, speaker_dim = 4, 8
        def forward(self, x, t, image, **kwargs):
            return diffusion.normalize_speaker(target)
    result = diffusion.sample(Oracle(), images, initial_noise=noise)
    torch.testing.assert_close(result, target)
    with pytest.raises(ValueError, match="uncalibrated"):
        diffusion.sample(model, images, x0_max_norm=50)


def test_null_condition_blocks_both_image_paths_and_restores_mode():
    model, diffusion, images, targets, _ = components()
    noise = torch.randn_like(targets)
    model.train()
    first = diffusion.sample(model, images, initial_noise=noise, force_unconditional=True)
    assert model.training
    second = diffusion.sample(model, images.flip(0), initial_noise=noise, force_unconditional=True)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    conditional = diffusion.sample(model, images, initial_noise=noise)
    assert not torch.allclose(first, conditional)
    repeat = diffusion.sample(model, images, initial_noise=noise)
    torch.testing.assert_close(conditional, repeat, rtol=0, atol=0)


def test_unknown_actors_and_multi_actor_negatives():
    mask = negative_mask(["a", "b", "c", "d"], ["", "", "actor1|actor2", "actor2"], "cpu")
    assert mask[0, 1]
    assert not mask[2, 3]
    assert not mask.diag().any()


def test_backward_and_checkpoint_compatibility(tmp_path):
    from src.methods.m2.inference import load_m2, predict_speaker_embeddings
    model, diffusion, images, targets, config = components()
    keys = [str(i) for i in range(12)]
    losses = objective_v6(model, diffusion, images, targets, keys, keys)
    losses["total"].backward()
    assert all(torch.isfinite(v) for v in losses.values())
    assert model.image_projection[1].weight.grad.norm() > 0
    path = tmp_path / "model.pt"
    torch.save({"architecture": "M2DenoiserV6", "prediction_type": "x0",
                "config": {"model": config, "diffusion": {"num_timesteps": 20, "sample_steps": 10}},
                "model_state_dict": model.state_dict(), "diffusion_state_dict": diffusion.state_dict()}, path)
    loaded, restored, _ = load_m2(path, "cpu")
    fixed = torch.randn_like(targets)
    torch.testing.assert_close(diffusion.sample(model, images, initial_noise=fixed),
                               restored.sample(loaded, images, initial_noise=fixed))
    assert predict_speaker_embeddings(loaded, restored, images, samples_per_character=2).shape == (12, 2, 8)
    assert load_v6(path)[0].speaker_dim == 8


def test_mean_collapse_cannot_pass_gate():
    summary = dict(raw_norm_mape=0.0, raw_norm_relative_error_p90=0.0, residual_norm_mape=1.0,
                   centered_cosine=0.0, shuffle_gap=0.0, unconditional_gap=0.0,
                   shuffle_gap_ci95=[0, 0], unconditional_gap_ci95=[0, 0], r1=0.0, characters=10)
    thresholds = dict(max_raw_norm_mape=.1, max_raw_norm_p90=.2, max_residual_norm_mape=.25,
                      min_centered_cosine=.1, min_condition_gap=.02)
    assert not quality_gate(summary, thresholds)["passed"]
    assert np.all(derangement(10, 42) != np.arange(10))


def test_synthetic_overfit_learns_image_and_norm():
    """A small learnable mapping must improve after actual diffusion training.

    This is a training-set diagnostic, not evidence of real-data generalization.
    """
    model, diffusion, images, targets, _ = components()
    keys = [str(i) for i in range(len(images))]
    dataset = SimpleNamespace(keys=keys, actors=keys, images=images, targets=targets)
    class Data:
        def __len__(self):
            return len(keys)
    data = Data()
    data.__dict__.update(dataset.__dict__)
    before, _, _ = evaluate_v6(model, diffusion, data, [11, 22], steps=10, batch_size=12)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=0)
    for _ in range(250):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = objective_v6(model, diffusion, images, targets, keys, keys)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    after, _, _ = evaluate_v6(model, diffusion, data, [11, 22], steps=10, batch_size=12)
    assert after["centered_cosine"] > before["centered_cosine"] + .4
    assert after["shuffle_gap"] > .3
    assert after["raw_norm_mape"] < .15
    assert after["residual_norm_mape"] < .25
    print({"before": before, "after": after})


def test_data_preparation_is_split_safe_and_audited(tmp_path, monkeypatch):
    import csv
    import json
    from src.methods.m2.v6_data import prepare_data, PrototypeDatasetV6
    from src.methods.data import embedding_loader
    monkeypatch.setattr(embedding_loader, "load_character_images",
                        lambda *a: ({f"g:{i}": [np.ones(768, np.float32)] for i in range(7)}, []))
    root, out = tmp_path / "repo", tmp_path / "prepared"
    for folder in ("splits", "manifests", "data/embeddings/clip-l14", "data/embeddings/qwen-spk_full"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    rows = []
    for i, split in enumerate(["train", "train", "val", "val", "test", "test", "val"]):
        rows.append(dict(char_uid=f"g:{i}", game="g", group_id=f"g:{i}", split=split, multi_voice="False", cv_uids=f"a{i}"))
    with (root / "splits/main.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # g:6 uses the training g:0 image and must be excluded from validation.
    chars = [{"char_uid": f"g:{i}", "images": [{"path": f"data/raw/g/images/{i if i != 6 else 0}/00.png"}]} for i in range(7)]
    (root / "manifests/g_characters.jsonl").write_text("\n".join(json.dumps(r) for r in chars))
    clips = [{"clip_uid": f"clip{i}", "char_uid": f"g:{i}", "exclude": False, "audio_sha1": f"hash{i}"} for i in range(7)]
    # A shared extra test clip must not influence either prototype.
    clips += [{"clip_uid": "shared", "char_uid": "g:4", "exclude": False, "audio_sha1": "hash0"}]
    (root / "manifests/g_clips.jsonl").write_text("\n".join(json.dumps(r) for r in clips))
    np.savez(root / "data/embeddings/clip-l14/g.npz", keys=[f"g/images/{i}/00" for i in range(6)], emb=np.ones((6, 768)))
    np.savez(root / "data/embeddings/qwen-spk_full/g.npz", keys=[c["clip_uid"] for c in clips], emb=np.ones((8, 2048)))
    # Give train g:0 another clean clip, since hash0 is shared and removed.
    clips += [{"clip_uid": "clean0", "char_uid": "g:0", "exclude": False, "audio_sha1": "clean0"}]
    (root / "manifests/g_clips.jsonl").write_text("\n".join(json.dumps(r) for r in clips))
    np.savez(root / "data/embeddings/qwen-spk_full/g.npz", keys=[c["clip_uid"] for c in clips], emb=np.ones((9, 2048)))
    audit = prepare_data(root, out)
    assert "shared" in audit["excluded_audio"] and "clip0" in audit["excluded_audio"]
    assert any(r["char_uid"] == "g:6" for r in audit["exclusions"])
    train, val = PrototypeDatasetV6(out, "train"), PrototypeDatasetV6(out, "val")
    assert not set(train.keys) & set(val.keys)
    assert len(val) == 2
    with (out / "train.npz").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="changed"):
        PrototypeDatasetV6(out, "train")
