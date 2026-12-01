"""Audited test-only M1 -> native Qwen -> WavLM-SV evaluation.

No ground-truth speaker vector or audio is passed to M1 or Qwen. Cached
ground-truth vectors are joined through manifests, never parsed from clip IDs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_archive(path, keys, emb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, keys=np.asarray(keys, dtype=str), emb=np.asarray(emb, dtype=np.float32))
    temporary.replace(path)


def unit(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or np.any(norms < 1e-8):
        raise ValueError("Invalid or zero-norm embeddings")
    return vectors / norms


def archive(path, dimension):
    with np.load(path, allow_pickle=False) as data:
        keys = np.asarray(data["keys"]).astype(str)
        emb = np.asarray(data["emb"], dtype=np.float32)
    if keys.ndim != 1 or emb.shape != (len(keys), dimension) or len(set(keys)) != len(keys):
        raise ValueError(f"Invalid keys or embedding shape in {path}")
    unit(emb)
    return dict(zip(keys.tolist(), emb))


def read_splits(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup, groups = {}, {}
    for row in rows:
        uid, part = row["char_uid"], row["split"]
        if not uid or uid in lookup or part not in {"train", "val", "test"}:
            raise ValueError(f"Duplicate/invalid split identity: {uid}")
        if not uid.startswith(row["game"] + ":"):
            raise ValueError(f"Game/character mismatch: {uid}")
        group = row.get("group_id") or uid
        if group in groups and groups[group] != part:
            raise ValueError(f"Cross-split character group: {group}")
        groups[group] = part
        lookup[uid] = row
    if not any(r["split"] == "test" for r in rows):
        raise ValueError("Empty test split")
    return lookup


def audit_checkpoint(checkpoint):
    config = checkpoint.get("config", {})
    data, model = config.get("data", {}), config.get("model", {})
    if data.get("speaker_encoder") != "qwen-speaker" or data.get("image_encoder") != "clip-l14":
        raise ValueError("Checkpoint must explicitly declare CLIP-L14 -> Qwen-speaker training; dimension alone is insufficient")
    if model != {"input_dim": 768, "hidden_dim": 1024, "output_dim": 2048, "normalize_output": False}:
        raise ValueError("Checkpoint is not the supported raw-scale M1 architecture")
    if data.get("split_file") != "splits/main.csv":
        raise ValueError("Checkpoint was configured for a different split file")
    return config


def prepare(root, checkpoint_path, output):
    """Preflight all test rows and construct a fixed, complete test gallery."""
    import torch
    from src.methods.data.embedding_loader import load_character_images, image_path_to_key
    from src.methods.data.prototype_builder import load_jsonl, is_valid_clip

    splits = read_splits(root / "splits/main.csv")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = audit_checkpoint(checkpoint)
    tests = sorted(uid for uid, row in splits.items() if row["split"] == "test")
    images, groundtruth, clip_ids = {}, {}, {}
    inputs = [root / "splits/main.csv", checkpoint_path]
    # Detect cross-split reuse of images, audio content hashes and paths.
    seen_assets = {}
    image_leakage = []
    audio_assets = defaultdict(set)
    candidate_clips = defaultdict(list)
    clip_vectors = {}
    def register(kind, identity, uid):
        if not identity or uid not in splits:
            return
        key = (kind, identity)
        part = splits[uid]["split"]
        if key in seen_assets and seen_assets[key][0] != part:
            image_leakage.append({"image_key": identity, "char_uid": uid, "split": part,
                                  "other_char_uid": seen_assets[key][1], "other_split": seen_assets[key][0]})
        else:
            seen_assets[key] = (part, uid)

    for game in sorted({r["game"] for r in splits.values()}):
        char_path = root / "manifests" / f"{game}_characters.jsonl"
        clip_path = root / "manifests" / f"{game}_clips.jsonl"
        image_path = root / "data/embeddings/clip-l14" / f"{game}.npz"
        voice_path = root / "data/embeddings/wavlm-sv" / f"{game}.npz"
        inputs.extend([char_path, clip_path, image_path, voice_path])
        archive(image_path, 768)  # Reject duplicate keys before the existing loader.
        for char in load_jsonl(char_path):
            for item in char.get("images", []):
                if item.get("path"):
                    register("image", image_path_to_key(item["path"]), char["char_uid"])
        game_images, _ = load_character_images(root, game, "clip-l14")
        images.update({uid: np.mean(v, axis=0) for uid, v in game_images.items() if uid in tests})
        voices = archive(voice_path, 512)
        seen_clips = set()
        for clip in load_jsonl(clip_path):
            cid, uid = clip["clip_uid"], clip["char_uid"]
            if cid in seen_clips:
                raise ValueError(f"Duplicate manifest clip ID: {cid}")
            seen_clips.add(cid)
            if not uid.startswith(game + ":"):
                raise ValueError(f"Manifest game mismatch: {uid}")
            if uid in splits:
                for field in ("audio_sha1", "wav16_path"):
                    if clip.get(field):
                        audio_assets[(field, clip[field])].add(splits[uid]["split"])
            if uid in tests and is_valid_clip(clip) and not clip.get("duplicate_of"):
                if cid not in voices:
                    raise ValueError(f"Missing ground-truth WavLM clip: {cid}")
                candidate_clips[uid].append(clip)
                if cid in clip_vectors:
                    raise ValueError(f"Cross-game duplicate clip ID: {cid}")
                clip_vectors[cid] = voices[cid]

    excluded_audio = []
    for uid, clips in candidate_clips.items():
        ids = []
        for clip in clips:
            shared = any(len(audio_assets[(field, clip[field])]) > 1
                         for field in ("audio_sha1", "wav16_path") if clip.get(field))
            if shared:
                excluded_audio.append({"char_uid": uid, "clip_uid": clip["clip_uid"], "reason": "cross_split_audio"})
            else:
                ids.append(clip["clip_uid"])
        if ids:
            ids.sort()
            groundtruth[uid] = unit(unit(np.stack([clip_vectors[cid] for cid in ids])).mean(axis=0))
            clip_ids[uid] = ids

    coverage = []
    for uid in tests:
        reasons = []
        if uid not in images:
            reasons.append("missing_clip_image")
        if uid not in groundtruth:
            reasons.append("missing_groundtruth_wavlm")
        if splits[uid].get("multi_voice", "").lower() == "true":
            reasons.append("multi_voice")
        coverage.append({"char_uid": uid, "status": "blocked" if reasons else "ready", "reasons": reasons})
    audit = {"test_characters": len(tests), "coverage": coverage, "excluded_audio": excluded_audio,
             "cross_split_images": image_leakage,
             "checkpoint_config": config, "groundtruth_clip_ids": clip_ids,
             "input_sha256": {str(p.resolve()): digest(p) for p in inputs},
             "training_split_provenance": "Checkpoint stores split path, not training-time split hash; historical membership cannot be proven retroactively",
             "groundtruth_preprocessing": "Existing src.embed wavlm-sv cache: 16kHz, first 15 seconds, repeat to >=1 second, unit x-vectors; normalize clip mean"}
    write_json(output / "preflight.json", audit)
    if any("test" in (r["split"], r["other_split"]) for r in image_leakage):
        raise ValueError(f"Cross-split image reuse detected; see {output / 'preflight.json'}. Fix split/training provenance before evaluation.")
    if any(row["reasons"] for row in coverage):
        raise ValueError(f"Incomplete full-test coverage; see {output / 'preflight.json'}")
    return tests, splits, np.stack([images[k] for k in tests]), np.stack([groundtruth[k] for k in tests]), audit


def task_seed(seed, uid, prompt_id):
    return int(fingerprint([seed, uid, prompt_id])[:8], 16)


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def valid_audio(path):
    import soundfile as sf
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        return sr > 0 and len(wav) > 0 and bool(np.isfinite(wav).all()) and bool(np.any(wav != 0))
    except (OSError, RuntimeError):
        return False


def reusable_wav(path, signature):
    sidecar = path.with_suffix(".json")
    if not path.is_file() or not sidecar.is_file():
        return False
    try:
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
        return saved["signature"] == signature and saved["wav_sha256"] == digest(path) and valid_audio(path)
    except (ValueError, KeyError, OSError):
        return False


class WavLMExtractor:
    """Same model, feature extractor and short-clip rule as src.embed."""
    def __init__(self, device):
        from transformers import AutoFeatureExtractor, WavLMForXVector
        from src.embed import MODELS
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(MODELS["wavlm-sv"])
        self.model = WavLMForXVector.from_pretrained(MODELS["wavlm-sv"]).eval().to(device)

    def encode(self, path):
        import soundfile as sf
        import soxr
        import torch
        from src.embed import min_length, unit as storage_unit
        waveform, sr = sf.read(path, dtype="float32", always_2d=True)
        if not len(waveform) or not np.isfinite(waveform).all():
            raise ValueError(f"Invalid audio: {path}")
        waveform = waveform.mean(axis=1)
        if sr != 16000:
            waveform = soxr.resample(waveform, sr, 16000)
        waveform = min_length(waveform[:15 * 16000])
        inputs = self.fe([waveform], sampling_rate=16000, padding=True,
                         return_attention_mask=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            embedding = storage_unit(self.model(**inputs).embeddings)[0].astype(np.float32)
        if embedding.shape != (512,):
            raise ValueError("WavLM must return a 512D x-vector")
        return unit(embedding)


def score(keys, generated, groundtruth, splits):
    """Full test gallery. Ties receive the pessimistic (worst tied) rank."""
    if len(set(keys)) != len(keys) or generated.shape != groundtruth.shape or len(generated) != len(keys) or not len(keys):
        raise ValueError("Metric identity/shape mismatch")
    similarities = np.clip(unit(generated) @ unit(groundtruth).T, -1, 1)
    rows = []
    actors = [set(filter(None, splits[k].get("cv_uids", "").split("|"))) for k in keys]
    for i, uid in enumerate(keys):
        sim = similarities[i]
        rank = int(np.count_nonzero(sim >= sim[i]))
        same_actor = np.asarray([bool(actors[i] & a) for a in actors])
        actor_rank = None
        if actors[i]:
            best = sim[same_actor].max()
            actor_rank = 1 + int(np.count_nonzero((sim >= best) & ~same_actor))
        rows.append({"char_uid": uid, "game": splits[uid]["game"], "actor_ids": splits[uid].get("cv_uids", ""),
                     "actor_seen": splits[uid].get("actor_seen", "unknown"),
                     "cosine": float(sim[i]), "retrieval_rank": rank, "top1": int(rank <= 1),
                     "top5": int(rank <= min(5, len(keys))), "reciprocal_rank": 1 / rank,
                     "actor_rank": actor_rank, "retrieved_char_uid": keys[int(np.argmax(sim))]})
    def aggregate(subset):
        actor_rows = [r for r in subset if r["actor_rank"] is not None]
        return {"characters": len(subset), "cosine_mean": float(np.mean([r["cosine"] for r in subset])),
                "cosine_std": float(np.std([r["cosine"] for r in subset])),
                "r1": float(np.mean([r["top1"] for r in subset])), "r5": float(np.mean([r["top5"] for r in subset])),
                "mrr": float(np.mean([r["reciprocal_rank"] for r in subset])),
                "actor_characters": len(actor_rows),
                "actor_r1": float(np.mean([r["actor_rank"] <= 1 for r in actor_rows])) if actor_rows else None,
                "actor_r5": float(np.mean([r["actor_rank"] <= min(5, len(keys)) for r in actor_rows])) if actor_rows else None}
    summary = aggregate(rows)
    summary.update({"gallery": "all_test_characters", "gallery_size": len(keys), "tie_policy": "pessimistic",
                    "by_actor_seen": {v: aggregate([r for r in rows if r["actor_seen"] == v]) for v in sorted({r["actor_seen"] for r in rows})}})
    return rows, summary
