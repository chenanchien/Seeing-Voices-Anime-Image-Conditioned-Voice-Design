"""Compact, character-balanced raw Qwen prototype data for V6."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def prepare_data(root, output):
    from src.methods.data.embedding_loader import load_character_images, image_path_to_key
    from src.methods.data.prototype_builder import load_jsonl
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Use a new, empty prepared-data directory")
    with (root / "splits/main.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {r["char_uid"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate split IDs")
    groups = defaultdict(set)
    for r in rows:
        if r["split"] not in {"train", "val", "test"} or not r["char_uid"].startswith(r["game"] + ":"):
            raise ValueError("Invalid split/game identity")
        groups[r.get("group_id") or r["char_uid"]].add(r["split"])
    if any(len(v) > 1 for v in groups.values()):
        raise ValueError("Character groups cross splits")
    inputs = {"splits/main.csv": sha256(root / "splits/main.csv")}
    candidates, images = {}, {}
    audio_owners, image_owners = defaultdict(set), defaultdict(set)
    for game in sorted({r["game"] for r in rows}):
        chars_path = root / "manifests" / f"{game}_characters.jsonl"
        clips_path = root / "manifests" / f"{game}_clips.jsonl"
        image_path = root / "data/embeddings/clip-l14" / f"{game}.npz"
        for path in (chars_path, clips_path, image_path):
            inputs[path.relative_to(root).as_posix()] = sha256(path)
        with np.load(image_path, allow_pickle=False) as data:
            image_keys, vectors = data["keys"].astype(str).tolist(), data["emb"]
            if (len(set(image_keys)) != len(image_keys) or vectors.shape != (len(image_keys), 768)
                    or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors.astype(np.float32), axis=1) < 1e-8)):
                raise ValueError(f"Invalid CLIP archive: {image_path}")
        for character in load_jsonl(chars_path):
            uid = character["char_uid"]
            if uid not in lookup:
                continue
            for image in character.get("images", []):
                if image.get("path"):
                    image_owners[image_path_to_key(image["path"])].add(uid)
        mapping, _ = load_character_images(root, game, "clip-l14")
        images.update({uid: np.mean(v, axis=0).astype(np.float32) for uid, v in mapping.items()})
        game_clips, ids = [], set()
        for clip in load_jsonl(clips_path):
            cid, uid = clip["clip_uid"], clip["char_uid"]
            if cid in ids or not uid.startswith(game + ":"):
                raise ValueError(f"Manifest identity mismatch: {cid}")
            ids.add(cid)
            if uid not in lookup:
                continue
            for field in ("audio_sha1", "wav16_path"):
                if clip.get(field):
                    audio_owners[(field, clip[field])].add(lookup[uid]["split"])
            if clip.get("exclude") is False and not clip.get("duplicate_of"):
                game_clips.append(clip)
        candidates[game] = game_clips
    # Remove held-out characters whose image is shared across splits; do not alter training membership.
    excluded = {}
    shared_images = []
    for key, owners in image_owners.items():
        if len({lookup[uid]["split"] for uid in owners}) > 1:
            shared_images.append({"key": key, "characters": sorted(owners)})
            for uid in owners:
                if lookup[uid]["split"] != "train":
                    excluded[uid] = "cross_split_shared_image"
    prototypes, clip_counts, omitted_audio = {}, {}, []
    for game, clips in candidates.items():
        path = root / "data/embeddings/qwen-spk_full" / f"{game}.npz"
        inputs[path.relative_to(root).as_posix()] = sha256(path)
        with np.load(path, allow_pickle=False) as data:
            keys, emb = data["keys"].astype(str).tolist(), data["emb"]
        if len(set(keys)) != len(keys) or emb.shape != (len(keys), 2048) or not np.isfinite(emb).all():
            raise ValueError(f"Invalid Qwen archive: {path}")
        norms = np.linalg.norm(emb.astype(np.float32), axis=1)
        if np.any(norms <= 1e-8) or np.allclose(norms, 1, rtol=.02, atol=.02):
            raise ValueError("V6 requires raw, non-unit Qwen targets")
        index = {key: i for i, key in enumerate(keys)}
        sums, counts = {}, defaultdict(int)
        for clip in clips:
            uid, cid = clip["char_uid"], clip["clip_uid"]
            if cid not in index:
                raise ValueError(f"Missing usable Qwen clip: {cid}")
            if any(len(audio_owners[(field, clip[field])]) > 1
                   for field in ("audio_sha1", "wav16_path") if clip.get(field)):
                omitted_audio.append(cid)
                continue
            if uid not in sums:
                sums[uid] = np.zeros(2048, np.float64)
            sums[uid] += emb[index[cid]].astype(np.float64)
            counts[uid] += 1
        prototypes.update({uid: (s / counts[uid]).astype(np.float32) for uid, s in sums.items()})
        clip_counts.update(counts)
        del emb
    audit = {"schema": 6, "target": "raw_qwen_character_mean", "image_pooling": "mean_clip_l14",
             "input_sha256": inputs, "shared_images": shared_images, "excluded_audio": omitted_audio,
             "exclusions": [], "splits": {}, "archives": {}}
    for r in rows:
        uid = r["char_uid"]
        reason = excluded.get(uid)
        if r["multi_voice"].lower() == "true":
            reason = "multi_voice"
        elif uid not in prototypes:
            reason = "missing_prototype"
        elif uid not in images:
            reason = "missing_image"
        if reason:
            excluded[uid] = reason
            audit["exclusions"].append({"char_uid": uid, "split": r["split"], "reason": reason})
    for split in ("train", "val", "test"):
        selected = sorted(uid for uid, r in lookup.items() if r["split"] == split and uid not in excluded)
        if len(selected) < 2:
            raise ValueError(f"Insufficient {split} data")
        path = output / f"{split}.npz"
        np.savez_compressed(path, keys=np.asarray(selected),
                            images=np.stack([images[k] for k in selected]),
                            targets=np.stack([prototypes[k] for k in selected]),
                            actors=np.asarray([lookup[k]["cv_uids"] for k in selected]),
                            games=np.asarray([lookup[k]["game"] for k in selected]),
                            clip_counts=np.asarray([clip_counts[k] for k in selected]))
        audit["splits"][split] = {"available": len(selected), "total": sum(r["split"] == split for r in rows)}
        audit["archives"][f"{split}.npz"] = sha256(path)
    write_json(output / "manifest.json", audit)
    return audit


class PrototypeDatasetV6(Dataset):
    def __init__(self, directory, split):
        if split not in {"train", "val", "test"}:
            raise ValueError("Invalid split")
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema") != 6 or self.manifest.get("target") != "raw_qwen_character_mean":
            raise ValueError("Unsupported prepared data")
        path = directory / f"{split}.npz"
        if sha256(path) != self.manifest["archives"][path.name]:
            raise ValueError("Prepared data changed after audit")
        with np.load(path, allow_pickle=False) as data:
            self.keys, self.actors = data["keys"].astype(str).tolist(), data["actors"].astype(str).tolist()
            self.images = torch.from_numpy(data["images"].astype(np.float32))
            self.targets = torch.from_numpy(data["targets"].astype(np.float32))
        n = len(self.keys)
        if n < 2 or len(set(self.keys)) != n or len(self.actors) != n or self.images.shape != (n, 768) or self.targets.shape != (n, 2048):
            raise ValueError("Prepared data identity/shape mismatch")
        for values in (self.images, self.targets):
            if not torch.isfinite(values).all() or (values.norm(dim=-1) < 1e-8).any():
                raise ValueError("Invalid prepared vectors")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return self.images[i], self.targets[i], self.keys[i], self.actors[i]
