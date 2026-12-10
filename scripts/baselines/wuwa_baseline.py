"""Local pilot for the image-to-Qwen speaker embedding regression (B2).

Reads the private team archives in cloud/ directly. Writes local results to
runs/wuwa-baseline. The pilot split is provisional and must be replaced by the
team's official split for reporting final benchmark results.
"""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import soundfile as sf
import torch
from torch import nn
from huggingface_hub import snapshot_download
from qwen_tts import Qwen3TTSModel
from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

from qwen_seed_repro import MODEL, MODEL_REVISION
from dataset_paths import default_cloud_path


TEXT = "今日はとてもいい天気ですね。一緒に散歩に行きませんか。"


def load_jsonl(archive, name):
    return [json.loads(line) for line in archive.extractfile(name) if line.strip()]


def read_audio(archive, name):
    audio, rate = sf.read(io.BytesIO(archive.extractfile(name).read()), dtype="float32")
    if rate != 24000 or audio.ndim != 1:
        raise ValueError(f"Expected mono 24 kHz audio: {name}")
    return audio, rate


def load_data(cloud, image_encoder):
    with tarfile.open(cloud / "embeddings.tar") as archive:
        raw = archive.extractfile(f"embeddings/{image_encoder}/wuwa.npz").read()
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            image_vectors = dict(zip(data["keys"], data["emb"].astype(np.float32)))
    archive = tarfile.open(cloud / "seeing-voices_wuwa.tar")
    chars = load_jsonl(archive, "wuwa/wuwa_characters.jsonl")
    clips = load_jsonl(archive, "wuwa/wuwa_clips.jsonl")
    by_char = defaultdict(list)
    for clip in clips:
        if not clip["is_battle_shout"] and clip["text_ja"] and 2 <= clip["duration_sec"] <= 12:
            by_char[clip["char_uid"]].append(clip)
    items = []
    for char in chars:
        keys = [str(Path(im["image"]).with_suffix("")).replace("\\", "/")
                for im in char["images"]]
        vectors = [image_vectors[key] for key in keys if key in image_vectors]
        refs = sorted(by_char[char["char_uid"]], key=lambda r: r["clip_uid"])
        if vectors and len(refs) >= 2:
            items.append((char["char_uid"], np.mean(vectors, axis=0), refs))
    return archive, items


def normalize(vector):
    return torch.nn.functional.normalize(vector, dim=-1)


def extract(model, audio, rate):
    with torch.inference_mode():
        value = model.model.extract_speaker_embedding(audio=audio, sr=rate)
    return value.detach().float().cpu().reshape(-1)


def synthesize(model, vector, destination):
    prompt = VoiceClonePromptItem(
        ref_code=None, ref_spk_embedding=vector.to("cuda:0", dtype=torch.bfloat16),
        x_vector_only_mode=True, icl_mode=False,
    )
    torch.manual_seed(42)
    wavs, rate = model.generate_voice_clone(
        text=TEXT, language="Japanese", voice_clone_prompt=[prompt],
        max_new_tokens=512,
    )
    sf.write(destination, wavs[0], rate)
    return extract(model, wavs[0].astype(np.float32), rate)


def fit(x, y, train, val):
    model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(),
                          nn.Linear(128, y.shape[1]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best_loss = float("inf")
    best_state = None
    for _ in range(300):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x[train]), y[train])
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val_loss = nn.functional.mse_loss(model(x[val]), y[val]).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", type=Path, default=default_cloud_path())
    parser.add_argument("--output", type=Path, default=Path("runs/wuwa-baseline"))
    parser.add_argument("--image-encoder", choices=("clip-l14", "siglip"), default="clip-l14")
    parser.add_argument("--refs", type=int, default=5)
    parser.add_argument("--audio-examples", type=int, default=2)
    args = parser.parse_args()
    if args.refs < 1 or args.audio_examples < 0:
        parser.error("refs must be positive and audio-examples nonnegative")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    archive, items = load_data(args.cloud, args.image_encoder)
    with archive:
        if len(items) < 10:
            raise ValueError("Too few characters with image and voice data")
        print(f"Eligible characters: {len(items)}", flush=True)
        snapshot = snapshot_download(repo_id=MODEL, revision=MODEL_REVISION, local_files_only=True)
        tts = Qwen3TTSModel.from_pretrained(
            snapshot, local_files_only=True, device_map="cuda:0",
            dtype=torch.bfloat16, attn_implementation="sdpa",
        )
        ids, features, prototypes, heldout = [], [], [], []
        for index, (uid, image, refs) in enumerate(items, 1):
            order = rng.permutation(len(refs))
            selected = [refs[i] for i in order[:min(args.refs, len(refs) - 1)]]
            held = refs[int(order[-1])]
            vectors = [extract(tts, *read_audio(archive, ref["audio"])) for ref in selected]
            ids.append(uid)
            features.append(image)
            prototypes.append(normalize(torch.stack(vectors).mean(0)))
            heldout.append(extract(tts, *read_audio(archive, held["audio"])))
            print(f"Extracted {index}/{len(items)}", flush=True)

    x = normalize(torch.from_numpy(np.stack(features)))
    y = torch.stack(prototypes)
    h = normalize(torch.stack(heldout))
    order = rng.permutation(len(ids))
    n_test = max(1, round(len(ids) * 0.1))
    n_val = n_test
    test = order[:n_test]
    val = order[n_test:n_test + n_val]
    train = order[n_test + n_val:]
    mapper = fit(x, y, train, val)
    with torch.no_grad():
        predictions = normalize(mapper(x[test]))
        baseline = normalize(y[train].mean(0))
        mse_cos = (predictions * y[test]).sum(-1).mean().item()
        mean_cos = (baseline * y[test]).sum(-1).mean().item()
        oracle_heldout_cos = (y[test] * h[test]).sum(-1).mean().item()
    torch.save(mapper.state_dict(), output / "b2_mlp.pt")
    np.savez_compressed(output / "speaker_prototypes.npz", keys=np.array(ids), emb=y.numpy())
    np.savez_compressed(output / "test_predictions.npz", keys=np.array(ids)[test],
                        emb=predictions.numpy())
    metrics = {
        "model": MODEL, "revision": MODEL_REVISION, "image_encoder": args.image_encoder,
        "refs_per_character_max": args.refs, "speaker_dim": y.shape[1],
        "train": len(train), "val": len(val), "test": len(test),
        "b2_prototype_cosine": mse_cos, "global_mean_prototype_cosine": mean_cos,
        "real_heldout_prototype_cosine": oracle_heldout_cos, "examples": [],
        "split": {name: [ids[i] for i in part] for name, part in
                  [("train", train), ("val", val), ("test", test)]},
    }
    for index, sample in enumerate(test[:args.audio_examples]):
        oracle_audio = synthesize(tts, y[sample], output / f"oracle_{index}.wav")
        b2_audio = synthesize(tts, predictions[index], output / f"b2_{index}.wav")
        metrics["examples"].append({
            "char_uid": ids[sample],
            "oracle_qwen_cosine_to_heldout": float(normalize(oracle_audio) @ h[sample]),
            "b2_qwen_cosine_to_heldout": float(normalize(b2_audio) @ h[sample]),
        })
        print(f"Synthesized test example {index + 1}", flush=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("split", "examples")}, indent=2))


if __name__ == "__main__":
    main()
