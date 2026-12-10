import csv
import json

import numpy as np
import pytest
import soundfile as sf

from src.methods.evaluation.m1_end_to_end import (
    archive, audit_checkpoint, digest, read_splits, reusable_wav, score,
    task_seed, unit, write_json,
)


def test_split_group_leakage_and_duplicate_ids(tmp_path):
    path = tmp_path / "split.csv"
    path.write_text("char_uid,game,group_id,split\ng:a,g,shared,train\ng:b,g,shared,test\n")
    with pytest.raises(ValueError, match="Cross-split"):
        read_splits(path)
    path.write_text("char_uid,game,group_id,split\ng:a,g,a,train\ng:a,g,a,test\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_splits(path)


def test_dimension_is_not_proof_of_qwen_compatibility():
    with pytest.raises(ValueError, match="explicitly declare"):
        audit_checkpoint({"config": {"model": {"output_dim": 2048}}})
    config = {"data": {"speaker_encoder": "qwen-speaker", "image_encoder": "clip-l14", "split_file": "splits/main.csv"},
              "model": {"input_dim": 768, "hidden_dim": 1024, "output_dim": 2048, "normalize_output": True}}
    with pytest.raises(ValueError, match="raw-scale"):
        audit_checkpoint({"config": config})
    config["model"]["normalize_output"] = False
    assert audit_checkpoint({"config": config}) == config


def test_retrieval_identity_actor_and_ties():
    keys = ["g:a", "g:b", "g:c"]
    splits = {k: {"game": "g", "cv_uids": a} for k, a in zip(keys, ["a", "a", "c"])}
    truth = np.eye(3, dtype=np.float32)
    rows, summary = score(keys, truth[[1, 0, 2]], truth, splits)
    assert summary["r1"] == pytest.approx(1 / 3)
    assert summary["actor_r1"] == 1
    assert rows[0]["retrieved_char_uid"] == "g:b"
    rows, summary = score(keys, np.ones((3, 3)), truth, splits)
    assert [r["retrieval_rank"] for r in rows] == [3, 3, 3]
    assert summary["r1"] == 0


def test_resume_requires_matching_settings_and_audio_hash(tmp_path):
    wav = tmp_path / "voice.wav"
    sf.write(wav, np.sin(np.arange(1600) / 10), 16000)
    assert not reusable_wav(wav, "expected")
    write_json(wav.with_suffix(".json"), {"signature": "expected", "wav_sha256": digest(wav)})
    assert reusable_wav(wav, "expected")
    assert not reusable_wav(wav, "changed")
    wav.write_bytes(b"broken")
    assert not reusable_wav(wav, "expected")


def test_seed_does_not_depend_on_resume_order():
    full = {uid: task_seed(42, uid, "p01") for uid in ["a", "b", "c"]}
    resumed = {uid: task_seed(42, uid, "p01") for uid in ["c", "b"]}
    assert all(full[k] == v for k, v in resumed.items())
    assert task_seed(42, "b", "p02") != full["b"]


def test_invalid_vectors_and_duplicate_archive(tmp_path):
    with pytest.raises(ValueError):
        unit(np.zeros(512))
    with pytest.raises(ValueError):
        unit(np.full(512, np.nan))
    path = tmp_path / "bad.npz"
    np.savez(path, keys=["a", "a"], emb=np.ones((2, 512)))
    with pytest.raises(ValueError):
        archive(path, 512)


def test_pipeline_and_resume_with_stub_models(tmp_path, monkeypatch):
    """Exercise actual orchestration/output/cache logic without downloading models."""
    import sys
    import types
    import torch
    from scripts import m1_evaluate_wavlm_secs as cli
    from src.methods.m1 import inference

    keys = ["g:a", "g:b"]
    splits = {k: {"game": "g", "cv_uids": k, "actor_seen": "unseen"} for k in keys}
    truth = np.eye(2, 512, dtype=np.float32)
    audit = {"input_sha256": {}, "groundtruth_clip_ids": {k: [k + ":clip"] for k in keys}, "training_split_provenance": "fixture"}
    monkeypatch.setattr(cli, "prepare", lambda *a: (keys, splits, np.ones((2, 768), np.float32), truth, audit))
    monkeypatch.setattr(inference, "load_m1", lambda *a: lambda batch: torch.ones((len(batch), 2048)))
    monkeypatch.setattr(cli.importlib.metadata, "version", lambda name: "test")
    calls, encodes = [], []
    class TTS:
        def __init__(self, **kwargs):
            self.tts = types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace(
                speaker_encoder_config=types.SimpleNamespace(enc_dim=2048))))
        def generate(self, speaker, text, path, **kwargs):
            assert speaker.shape == (2048,)
            assert kwargs["prototype_path"] is None
            calls.append(path)
            sf.write(path, np.random.uniform(-.2, .2, 1600), 16000)
    module = types.ModuleType("src.methods.tts.qwen_inference")
    module.QwenSpeakerInference = TTS
    monkeypatch.setitem(sys.modules, module.__name__, module)
    class Extractor:
        def __init__(self, *args):
            pass
        def encode(self, path):
            encodes.append(path)
            return truth[len(encodes) % 2]
    monkeypatch.setattr(cli, "WavLMExtractor", Extractor)
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([{"id": "p01", "text": "fixed test text"}]))
    output = tmp_path / "out"
    argv = ["evaluate", "--root", str(tmp_path), "--output-dir", str(output), "--prompts-file", str(prompts), "--num-prompts", "1", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert len(calls) == len(encodes) == 2
    summary = json.loads((output / "summary.json").read_text())
    assert summary["evaluated"] == summary["test_total"] == 2
    with (output / "per_character_results.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["char_uid"] for row in rows] == keys
    cli.main()
    assert len(calls) == len(encodes) == 2
    wav = next((output / "wav").rglob("*.wav"))
    original_hash = digest(wav)
    wav.write_bytes(b"interrupted")
    cli.main()
    assert len(calls) == 3
    assert digest(wav) == original_hash  # Identity-local RNG survives resume.
    monkeypatch.setattr(sys, "argv", argv + ["--seed", "43"])
    with pytest.raises(ValueError, match="settings changed"):
        cli.main()
