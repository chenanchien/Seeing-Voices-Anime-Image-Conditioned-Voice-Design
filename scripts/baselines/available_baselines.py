"""Run a cross-game baseline pilot using the official split and local archives.

Default limits: 8 train, 2 validation, 1 test character per available game.
Pass --full to use all eligible characters in available games. Outputs are
local course-research artifacts. No raw media is extracted or uploaded.
"""
import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import io
import json
from pathlib import Path
import csv
import shutil
import tarfile

import numpy as np
import torch
import soundfile as sf
from PIL import Image
from scipy.signal import resample_poly
from huggingface_hub import snapshot_download

from wuwa_baseline import read_audio, extract, normalize, synthesize, fit
from wuwa_b1 import VLM, TTS, TEXT, PROMPT
from qwen_seed_repro import MODEL, MODEL_REVISION
from dataset_paths import default_cloud_path

WAVLM = "microsoft/wavlm-base-plus-sv"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    temporary.replace(path)


def valid_wav(path):
    if not path.is_file():
        return False
    try:
        info = sf.info(path)
        return info.frames > 0 and info.samplerate == 24000 and info.channels == 1
    except (RuntimeError, ValueError):
        return False


def publish_wav(path, generate):
    if valid_wav(path):
        return
    temporary = path.with_name(path.stem + ".tmp.wav")
    generate(temporary)
    if not valid_wav(temporary):
        raise RuntimeError(f"Invalid generated audio: {temporary}")
    temporary.replace(path)


def read_rows(archive, name):
    return [json.loads(line) for line in archive.extractfile(name) if line.strip()]


def vectors(archive, name):
    with np.load(io.BytesIO(archive.extractfile(name).read()), allow_pickle=False) as data:
        return dict(zip(data["keys"], data["emb"].astype(np.float32)))


def choose_data(cloud, repo, full, refs, require_all_games=False):
    rng = np.random.default_rng(10423)
    with (repo / "splits/main.csv").open(encoding="utf8") as file:
        split = list(csv.DictReader(file))
    expected_games = {r["game"] for r in split}
    archive_games = {p.stem.removeprefix("seeing-voices_") for p in cloud.glob("seeing-voices_*.tar")}
    if require_all_games and expected_games - archive_games:
        raise ValueError(f"Missing game archives: {sorted(expected_games - archive_games)}")
    output = []
    with tarfile.open(cloud / "embeddings.tar") as emb_archive:
        for path in sorted(cloud.glob("seeing-voices_*.tar")):
            game = path.stem.removeprefix("seeing-voices_")
            if game not in {r["game"] for r in split}:
                continue
            official = {r["clip_uid"] for r in
                        (json.loads(line) for line in
                         (repo / "manifests" / f"{game}_clips.jsonl").open(encoding="utf8")
                         if line.strip()) if not r.get("exclude", True)}
            images = vectors(emb_archive, f"embeddings/clip-l14/{game}.npz")
            wavlm = vectors(emb_archive, f"embeddings/wavlm-sv/{game}.npz")
            with tarfile.open(path) as archive:
                chars = {r["char_uid"]: r for r in read_rows(archive, f"{game}/{game}_characters.jsonl")}
                clips = read_rows(archive, f"{game}/{game}_clips.jsonl")
                counts = Counter(r["clip_uid"] for r in clips)
                by_char = defaultdict(list)
                for clip in clips:
                    uid = clip["clip_uid"]
                    if (counts[uid] == 1 and uid in official and uid in wavlm
                            and not clip.get("is_battle_shout") and clip["category_norm"] != "battle"):
                        by_char[clip["char_uid"]].append(clip)
                eligible = defaultdict(list)
                for row in split:
                    uid = row["char_uid"]
                    if row["game"] != game or row["multi_voice"] == "True" or uid not in chars:
                        continue
                    paths = [i["image"] for i in chars[uid]["images"]
                             if "image" in i and i["image"].rsplit(".", 1)[0] in images]
                    paths = list(dict.fromkeys(paths))
                    candidates = sorted(by_char[uid], key=lambda clip: clip["clip_uid"])
                    audio_refs = [c for c in candidates if 1 <= c["duration_sec"] <= 15]
                    if not paths or len(audio_refs) < refs:
                        continue
                    ref_rng = np.random.default_rng(int(digest([10423, uid])[:16], 16)) if full else rng
                    sampled = [audio_refs[i] for i in ref_rng.choice(len(audio_refs), refs, replace=False)]
                    image = np.mean([images[p.rsplit(".", 1)[0]] for p in paths], axis=0)
                    target = normalize(torch.from_numpy(np.mean([wavlm[c["clip_uid"]] for c in candidates], axis=0)))
                    eligible[row["split"]].append({
                        "char_uid": uid, "game": game, "part": row["split"], "gender": row["gender"],
                        "archive": path, "images": paths, "image_vector": image,
                        "references": sampled, "wavlm_target": target,
                    })
                for part, limit in [("train", 8), ("val", 2), ("test", 1)]:
                    rows = eligible[part]
                    if not rows:
                        continue
                    chosen = rows if full else [rows[i] for i in rng.choice(len(rows), min(limit, len(rows)), replace=False)]
                    output.extend(chosen)
                print(f"{game}: eligible {dict((k, len(v)) for k, v in eligible.items())}", flush=True)
    if require_all_games and expected_games - {r["game"] for r in output}:
        raise ValueError(f"Games without eligible data: {sorted(expected_games - {r['game'] for r in output})}")
    return output


def generate_descriptions(items, cache, reusable=None):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    snapshot = snapshot_download(repo_id=VLM, cache_dir=cache, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, device_map="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    out = []
    for item in items:
        description_path = reusable / (item["b1_key"] + ".json") if reusable else None
        if description_path and description_path.exists():
            out.append(json.loads(description_path.read_text(encoding="utf8")))
            print(f"VLM {len(out)}/{len(items)} (cached)", flush=True)
            continue
        with tarfile.open(item["archive"]) as archive:
            images = []
            for image_path in item["images"][:3]:
                with Image.open(io.BytesIO(archive.extractfile(image_path).read())) as im:
                    image = im.convert("RGB")
                    image.thumbnail((560, 560))
                    images.append(image)
        messages = [{"role": "user", "content":
                     [{"type": "image", "image": im} for im in images]
                     + [{"type": "text", "text": PROMPT}]}]
        inputs = processor.apply_chat_template(messages, tokenize=True,
                       add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        desc = processor.batch_decode(ids[:, inputs["input_ids"].shape[-1]:],
                                      skip_special_tokens=True)[0].strip()
        if not desc:
            raise RuntimeError("VLM returned an empty description")
        out.append(desc)
        if description_path:
            write_json(description_path, desc)
        print(f"VLM {len(out)}/{len(items)}", flush=True)
    return out


def evaluate_wavlm(items, output, cache, methods=("oracle", "b2", "b1")):
    from transformers import AutoFeatureExtractor, WavLMForXVector
    snapshot = snapshot_download(repo_id=WAVLM, cache_dir=cache, local_files_only=True)
    fe = AutoFeatureExtractor.from_pretrained(snapshot, local_files_only=True)
    model = WavLMForXVector.from_pretrained(snapshot, local_files_only=True).eval().to("cuda")
    scores = []
    embeddings = {method: [] for method in methods}
    for i, item in enumerate(items):
        row = {"char_uid": item["char_uid"], "game": item["game"]}
        for method in methods:
            wav, rate = sf.read(output / f"{method}_{i}.wav", dtype="float32")
            if rate != 24000 or wav.ndim != 1:
                raise ValueError("Expected 24 kHz mono synthesized audio")
            audio = resample_poly(wav, 2, 3)[:240000]
            if len(audio) < 16000:
                audio = np.tile(audio, -(-16000 // len(audio)))[:16000]
            inp = fe([audio], sampling_rate=16000, padding=True,
                     return_attention_mask=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                emb = normalize(model(**inp).embeddings[0].float().cpu())
            row[method] = float(emb @ item["wavlm_target"])
            embeddings[method].append(emb)
        scores.append(row)
        print(f"WavLM {i+1}/{len(items)}", flush=True)
    targets = torch.stack([item["wavlm_target"] for item in items])
    n = len(items)
    diagnostics = {}
    if n > 1:
        off_diagonal = ~torch.eye(n, dtype=torch.bool)
        for method in methods:
            similarity = torch.stack(embeddings[method]) @ targets.T
            matched = similarity.diag().mean().item()
            mismatched = similarity[off_diagonal].mean().item()
            diagnostics[method] = {
                "matched_mean": matched,
                "mismatched_mean": mismatched,
                "matched_minus_mismatched": matched - mismatched,
                "top1_accuracy": float((similarity.argmax(dim=1) == torch.arange(n)).float().mean()),
                "top5_accuracy": float((similarity.topk(min(5, n), dim=1).indices == torch.arange(n)[:, None]).any(dim=1).float().mean()),
            }
        diagnostics["target_pairwise_mean"] = float((targets @ targets.T)[off_diagonal].mean())
    return scores, diagnostics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cloud", type=Path, default=default_cloud_path())
    ap.add_argument("--repo", type=Path, default=Path("Seeing-Voices-Anime-Image-Conditioned-Voice-Design"))
    ap.add_argument("--cache", type=Path, default=Path(".hf-b1"))
    ap.add_argument("--output", type=Path, default=Path("runs/available-pilot"))
    ap.add_argument("--refs", type=int, default=5)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--raw-speaker-embeddings", action="store_true",
                    help="Preserve Qwen's native speaker embedding scale for training and synthesis")
    ap.add_argument("--require-all-games", action="store_true", help="Fail if any official game is missing")
    ap.add_argument("--plan-only", action="store_true", help="Validate data and report cache hits without loading models")
    ap.add_argument("--reusable", type=Path, default=Path("runs/available-cache"))
    args = ap.parse_args()
    print(f"Dataset directory: {args.cloud.resolve()}", flush=True)
    if args.refs < 1:
        ap.error("--refs must be positive")
    speaker_scale = "raw_mean_v1" if args.raw_speaker_embeddings else "unit_mean_legacy"
    print(f"Qwen speaker embedding scale: {speaker_scale}", flush=True)
    torch.manual_seed(42)
    items = choose_data(args.cloud, args.repo, args.full, args.refs, args.require_all_games)
    counts = Counter(i["part"] for i in items)
    if any(counts[part] == 0 for part in ("train", "val", "test")):
        raise ValueError("Every official split must have at least one eligible character")
    print(f"Selected {dict(counts)}", flush=True)
    test = [i for i in items if i["part"] == "test"]
    plan = [{"char_uid": i["char_uid"], "game": i["game"], "part": i["part"],
             "reference_ids": [c["clip_uid"] for c in i["references"]]} for i in items]
    for row, item in zip(plan, items):
        archive_info = item["archive"].stat()
        item["prototype_key"] = digest([MODEL_REVISION, item["char_uid"], archive_info.st_size,
                                        archive_info.st_mtime_ns, row["reference_ids"]])
        if args.raw_speaker_embeddings:
            # Separate native-scale cache entries from the legacy unit-norm embeddings/audio.
            item["prototype_key"] = digest([item["prototype_key"], speaker_scale])
        item["b1_key"] = digest([VLM, TTS, PROMPT, TEXT, item["char_uid"], item["images"][:3],
                                 archive_info.st_size, archive_info.st_mtime_ns])
        row["prototype_key"] = item["prototype_key"]
        row["b1_key"] = item["b1_key"]
    plan_path = args.output / "split.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf8")) != plan:
        raise ValueError("Data or split changed; choose a new --output directory to reuse cached artifacts safely.")
    cache_counts = {
        "prototype": sum((args.reusable / (i["prototype_key"] + ".npy")).is_file() for i in items),
        "oracle": sum(valid_wav(args.reusable / (i["prototype_key"] + "-oracle.wav")) for i in test),
        "vlm": sum((args.reusable / (i["b1_key"] + ".json")).is_file() for i in test),
        "b1": sum(valid_wav(args.reusable / (i["b1_key"] + "-b1.wav")) for i in test),
    }
    print(f"Cache hits: {cache_counts}; total prototypes={len(items)}, test={len(test)}", flush=True)
    if args.plan_only:
        return
    from qwen_tts import Qwen3TTSModel
    args.output.mkdir(parents=True, exist_ok=True)
    args.reusable.mkdir(parents=True, exist_ok=True)
    write_json(plan_path, plan)
    snapshot = snapshot_download(repo_id=MODEL, revision=MODEL_REVISION, local_files_only=True)
    tts = Qwen3TTSModel.from_pretrained(snapshot, device_map="cuda:0", dtype=torch.bfloat16,
                                    attn_implementation="sdpa", local_files_only=True)
    for game in sorted({i["game"] for i in items}):
        indices = [j for j, row in enumerate(items) if row["game"] == game]
        cache_hits = 0
        with tarfile.open(items[indices[0]]["archive"]) as archive:
            for offset, j in enumerate(indices, 1):
                cached = args.reusable / (items[j]["prototype_key"] + ".npy")
                if cached.is_file():
                    items[j]["prototype"] = torch.from_numpy(np.load(cached, allow_pickle=False))
                    cache_hits += 1
                    continue
                refs = items[j]["references"]
                vecs = [extract(tts, *read_audio(archive, r["audio"])) for r in refs]
                prototype = torch.stack(vecs).mean(0)
                items[j]["prototype"] = prototype if args.raw_speaker_embeddings else normalize(prototype)
                temporary = cached.with_suffix(".tmp.npy")
                np.save(temporary, items[j]["prototype"].numpy(), allow_pickle=False)
                temporary.replace(cached)
                print(f"Qwen references {game}: {offset}/{len(indices)}", flush=True)
        print(f"Qwen references extracted: {game} ({len(indices)}, cached={cache_hits})", flush=True)
    x = normalize(torch.from_numpy(np.stack([i["image_vector"] for i in items])))
    y = torch.stack([i["prototype"] for i in items])
    if not torch.isfinite(y).all() or (y.norm(dim=1) <= 0).any():
        raise ValueError("Invalid speaker prototype embedding")
    prototype_norms = y.norm(dim=1)
    if args.raw_speaker_embeddings and float(prototype_norms.max()) <= 1.01:
        raise ValueError("Raw mode unexpectedly loaded only unit-scale embeddings")
    print(f"Speaker prototype norm: mean={prototype_norms.mean():.4f}, min={prototype_norms.min():.4f}, max={prototype_norms.max():.4f}", flush=True)
    indices = {part: [j for j, i in enumerate(items) if i["part"] == part] for part in ("train", "val", "test")}
    torch.manual_seed(42)
    checkpoint = args.output / "b2_mlp.pt"
    if checkpoint.exists():
        mapper = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU(),
                                     torch.nn.Linear(128, y.shape[1]))
        mapper.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        print("B2 MLP: resumed existing checkpoint", flush=True)
    else:
        print("B2 MLP: training on selected full split", flush=True)
        mapper = fit(x, y, indices["train"], indices["val"])
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(mapper.state_dict(), temporary)
        temporary.replace(checkpoint)
    with torch.no_grad():
        predicted = mapper(x[indices["test"]])
        if not args.raw_speaker_embeddings:
            predicted = normalize(predicted)
        # Cosine is scale-invariant; normalize copies only for this metric.
        b2_cos = float((normalize(predicted) * normalize(y[indices["test"]])).sum(-1).mean())
        b2_norms = predicted.norm(dim=1)
        b2_mse = float(torch.nn.functional.mse_loss(predicted, y[indices["test"]]))
    print(f"B2 prediction norm: mean={b2_norms.mean():.4f}; target cosine={b2_cos:.4f}", flush=True)
    np.savez_compressed(args.output / "speaker_prototypes.npz",
                        keys=np.array([i["char_uid"] for i in items]), emb=y.numpy(),
                        speaker_embedding_scale=np.array(speaker_scale))
    for i, item in enumerate(test):
        oracle_cache = args.reusable / (item["prototype_key"] + "-oracle.wav")
        publish_wav(oracle_cache, lambda p: synthesize(tts, item["prototype"], p))
        if not valid_wav(args.output / f"oracle_{i}.wav"):
            shutil.copyfile(oracle_cache, args.output / f"oracle_{i}.wav")
        publish_wav(args.output / f"b2_{i}.wav", lambda p: synthesize(tts, predicted[i], p))
        print(f"Oracle/B2 {i+1}/{len(test)}", flush=True)
    del tts
    gc.collect()
    torch.cuda.empty_cache()
    descriptions = generate_descriptions(test, args.cache, args.reusable)
    write_json(args.output / "descriptions.json", descriptions)
    gc.collect()
    torch.cuda.empty_cache()
    snapshot = snapshot_download(repo_id=TTS, cache_dir=args.cache, local_files_only=True)
    design = Qwen3TTSModel.from_pretrained(
        snapshot, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    for i, instruction in enumerate(descriptions):
        def generate(path):
            torch.manual_seed(42)
            wavs, sr = design.generate_voice_design(text=TEXT, language="Japanese",
                                                   instruct=instruction, max_new_tokens=512)
            sf.write(path, wavs[0], sr)
        cached = args.reusable / (test[i]["b1_key"] + "-b1.wav")
        publish_wav(cached, generate)
        if not valid_wav(args.output / f"b1_{i}.wav"):
            shutil.copyfile(cached, args.output / f"b1_{i}.wav")
        print(f"B1 {i+1}/{len(test)}", flush=True)
    del design
    gc.collect()
    torch.cuda.empty_cache()
    scores, diagnostics = evaluate_wavlm(test, args.output, args.cache)
    result = {"split": "official main", "full_available": args.full, "counts": dict(counts),
              "games": sorted({i["game"] for i in items}), "refs_per_character": args.refs,
              "speaker_embedding_scale": speaker_scale,
              "speaker_prototype_norms": {"mean": float(prototype_norms.mean()), "min": float(prototype_norms.min()), "max": float(prototype_norms.max())},
              "b2_prediction_norms": {"mean": float(b2_norms.mean()), "min": float(b2_norms.min()), "max": float(b2_norms.max())},
              "b2_embedding_mse": b2_mse, "b2_embedding_cosine": b2_cos, "wavlm_scores": scores,
              "wavlm_diagnostics": diagnostics,
              "wavlm_by_game": {game: {"n": len(rows), **{m: float(np.mean([r[m] for r in rows])) for m in ("oracle", "b1", "b2")}}
                                for game in sorted({r["game"] for r in scores})
                                for rows in [[r for r in scores if r["game"] == game]]},
              "wavlm_means": {m: float(np.mean([r[m] for r in scores])) for m in ("oracle", "b1", "b2")}}
    write_json(args.output / "metrics.json", result)
    print(result["wavlm_means"], flush=True)


if __name__ == "__main__":
    main()
