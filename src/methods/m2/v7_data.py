"""Per-clip memory-mapped data, with separate prototypes used only for supervision."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.methods.m2.v6_data import prepare_data as prepare_character_audit, sha256, write_json


def prepare_data_v7(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V7 preparation requires a new empty directory")
    output.mkdir(parents=True, exist_ok=True)
    # Reuse the exact split/group/image/audio leakage audit, not V6 training targets.
    audit = prepare_character_audit(root, output / "character_audit")
    excluded_clips = set(audit["excluded_audio"])
    metadata = {}
    selected = set()
    for split in ("train", "val", "test"):
        with np.load(output / "character_audit" / f"{split}.npz", allow_pickle=False) as data:
            metadata[split] = {k: data[k].copy() for k in ("keys", "images", "actors", "games")}
            selected.update(data["keys"].tolist())
    clips_by_character = defaultdict(list)
    for game in sorted({uid.split(":", 1)[0] for uid in selected}):
        with (root / "manifests" / f"{game}_clips.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                c = json.loads(line)
                if (c["char_uid"] in selected and c["clip_uid"] not in excluded_clips
                        and c.get("exclude") is False and not c.get("duplicate_of")
                        and c.get("category_norm") != "battle" and c.get("is_battle_shout") is False and c.get("lang") == "ja"):
                    clips_by_character[c["char_uid"]].append(c["clip_uid"])
    matrices, assignments = {}, defaultdict(list)
    manifest = {"schema": 7, "target": "raw_qwen_per_clip", "prototype_role": "auxiliary_only",
                "source_audit": audit, "archives": {}, "splits": {}, "exclusions": list(audit["exclusions"])}
    for split, meta in metadata.items():
        keep = [i for i, uid in enumerate(meta["keys"]) if clips_by_character[uid]]
        for uid in meta["keys"]:
            if not clips_by_character[uid]:
                manifest["exclusions"].append({"char_uid": str(uid), "split": split, "reason": "no_eligible_nonbattle_japanese_clips"})
        meta = metadata[split] = {k: v[keep] for k, v in meta.items()}
        if len(meta["keys"]) < 2:
            raise ValueError(f"Too few {split} characters")
        ids = [sorted(clips_by_character[uid]) for uid in meta["keys"]]
        counts = np.asarray([len(v) for v in ids], dtype=np.int64)
        offsets = np.concatenate([[0], counts.cumsum()])
        meta.update(offsets=offsets, clip_ids=np.asarray([cid for group in ids for cid in group]))
        matrices[split] = np.lib.format.open_memmap(output / f"{split}_clips.npy", mode="w+", dtype=np.float32,
                                                   shape=(int(offsets[-1]), 2048))
        for i, uid in enumerate(meta["keys"]):
            assignments[uid.split(":", 1)[0]].append((split, int(offsets[i]), ids[i]))
    for game, tasks in assignments.items():
        path = root / "data/embeddings/qwen-spk_full" / f"{game}.npz"
        expected = audit["input_sha256"][path.relative_to(root).as_posix()]
        if sha256(path) != expected:
            raise ValueError("Qwen source changed during preparation")
        with np.load(path, allow_pickle=False) as data:
            lookup = {str(k): i for i, k in enumerate(data["keys"])}
            vectors = data["emb"]
        for split, start, ids in tasks:
            matrices[split][start:start + len(ids)] = vectors[[lookup[cid] for cid in ids]].astype(np.float32)
        del vectors
    for split, meta in metadata.items():
        matrix = matrices[split]
        matrix.flush()
        targets, raw_norms, variances = [], [], []
        for start, end in zip(meta["offsets"][:-1], meta["offsets"][1:]):
            vectors = np.asarray(matrix[start:end], dtype=np.float64)
            target = vectors.mean(0)
            targets.append(target.astype(np.float32))
            raw_norms.append(np.linalg.norm(vectors, axis=1).mean())
            variances.append(np.square(vectors - target).sum(1).mean())
        meta.update(targets=np.stack(targets), clip_raw_norm_mean=np.asarray(raw_norms), clip_variance=np.asarray(variances))
        np.savez_compressed(output / f"{split}.npz", **meta)
        manifest["splits"][split] = {"available": len(meta["keys"]), "total": audit["splits"][split]["total"], "clips": len(matrix)}
    matrices.clear()
    manifest["train_actor_ids"] = sorted({a for ids in metadata["train"]["actors"] for a in str(ids).split("|") if a})
    for split in metadata:
        for name in (f"{split}.npz", f"{split}_clips.npy"):
            manifest["archives"][name] = sha256(output / name)
    write_json(output / "manifest.json", manifest)
    return manifest


class CharacterDataV7(Dataset):
    """Character view for prototypes/evaluation; utterances stay in a read-only mmap."""
    def __init__(self, directory, split):
        directory = Path(directory)
        if split not in {"train", "val", "test"}:
            raise ValueError("Invalid split")
        self.split = split
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema") != 7 or self.manifest.get("target") != "raw_qwen_per_clip":
            raise ValueError("V7 needs per-clip data, not V6 prototype archives")
        for name in (f"{split}.npz", f"{split}_clips.npy"):
            if sha256(directory / name) != self.manifest["archives"][name]:
                raise ValueError("Prepared V7 data changed")
        with np.load(directory / f"{split}.npz", allow_pickle=False) as data:
            self.keys, self.actors = data["keys"].astype(str).tolist(), data["actors"].astype(str).tolist()
            self.images = torch.from_numpy(data["images"].astype(np.float32))
            self.targets = torch.from_numpy(data["targets"].astype(np.float32))
            self.offsets = data["offsets"].copy()
            self.clip_ids = data["clip_ids"].astype(str).tolist()
            self.clip_raw_norm_mean = data["clip_raw_norm_mean"].copy()
            self.clip_variance = data["clip_variance"].copy()
        self.clips = np.load(directory / f"{split}_clips.npy", mmap_mode="r", allow_pickle=False)
        n = len(self.keys)
        if (n < 2 or len(set(self.keys)) != n or len(self.actors) != n or self.images.shape != (n, 768)
                or self.targets.shape != (n, 2048) or self.offsets.shape != (n + 1,)
                or self.offsets.dtype.kind not in "iu" or self.offsets[0] != 0 or np.any(np.diff(self.offsets) <= 0)
                or self.clips.shape != (int(self.offsets[-1]), 2048) or len(self.clip_ids) != len(self.clips)
                or len(set(self.clip_ids)) != len(self.clip_ids)):
            raise ValueError("Invalid V7 identity/offset/shape metadata")
        for tensor in (self.images, self.targets):
            if not torch.isfinite(tensor).all() or (tensor.norm(dim=-1) <= 1e-8).any():
                raise ValueError("Invalid V7 vectors")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return self.images[i], self.targets[i], self.keys[i], self.actors[i]

    def train_statistics(self):
        if self.split != "train":
            raise ValueError("Held-out data cannot fit normalization")
        means, second_moments = [], []
        for start, end in zip(self.offsets[:-1], self.offsets[1:]):
            values = np.asarray(self.clips[start:end], dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite training clips")
            means.append(values.mean(0))
            second_moments.append(np.square(values).mean())
        # Matches the character-balanced sampler, including within-character clip variance.
        mean = np.mean(means, axis=0)
        scale = np.sqrt(max(0., np.mean(second_moments) - np.square(mean).mean()))
        if scale <= 1e-8:
            raise ValueError("No training clip variance")
        return mean.astype(np.float32), float(scale)

    def residual_norm_reference(self, train_mean):
        mean = np.asarray(train_mean, dtype=np.float32)
        return np.asarray([np.linalg.norm(np.asarray(self.clips[a:b]) - mean, axis=1).mean()
                           for a, b in zip(self.offsets[:-1], self.offsets[1:])])


class ClipTrainingDataV7(Dataset):
    def __init__(self, characters):
        if characters.split != "train":
            raise ValueError("Only train clips may enter the optimizer")
        self.characters = characters
        counts = np.diff(characters.offsets)
        self.character_indices = np.repeat(np.arange(len(characters)), counts)
        self.weights = torch.as_tensor(1.0 / counts[self.character_indices], dtype=torch.double)

    def __len__(self):
        return len(self.character_indices)

    def __getitem__(self, index):
        c = self.characters
        i = int(self.character_indices[index])
        clip = torch.from_numpy(np.array(c.clips[index], dtype=np.float32, copy=True))
        if not torch.isfinite(clip).all():
            raise ValueError("Non-finite clip")
        return c.images[i], clip, c.targets[i], c.keys[i], c.actors[i]
