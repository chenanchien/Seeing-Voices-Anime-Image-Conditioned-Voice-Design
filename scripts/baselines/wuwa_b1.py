"""B1: character illustrations -> local VLM voice description -> VoiceDesign.

Use the same provisional test characters and Japanese sentence as B2.
All images, descriptions, and audio stay on this machine.
"""

import argparse
import gc
import hashlib
import io
import json
from pathlib import Path
import tarfile
from dataset_paths import default_cloud_path


VLM = "Qwen/Qwen3-VL-2B-Instruct"
TTS = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
TEXT = "今日はとてもいい天気ですね。一緒に散歩に行きませんか。"
PROMPT = (
    "Based only on these illustrations of the same fictional anime character, "
    "design a plausible Japanese-speaking voice. Write one concise English "
    "voice-design instruction (40-70 words) specifying perceived age range, "
    "voice gender presentation, pitch, timbre, resonance, speaking pace, "
    "articulation and emotional delivery. Use acoustic descriptions. "
    "Do not identify the character, name an actor, quote dialogue or describe "
    "clothing. Do not claim knowledge of the character's existing voice. "
    "Return only the instruction."
)


def select_characters(cloud, split_file, limit):
    from PIL import Image

    split = json.loads(split_file.read_text(encoding="utf-8"))["split"]["test"]
    if limit is not None:
        split = split[:limit]
    with tarfile.open(cloud / "seeing-voices_wuwa.tar") as archive:
        chars = {row["char_uid"]: row for row in
                 (json.loads(line) for line in
                  archive.extractfile("wuwa/wuwa_characters.jsonl") if line.strip())}
        selected = []
        for index, uid in enumerate(split):
            # Prefer the standard appearance. Use at most three images.
            images = sorted(chars[uid]["images"],
                            key=lambda im: (im["kind"] != "base", im["kind"] != "card", im["image"]))
            paths = list(dict.fromkeys(item["image"] for item in images))[:3]
            if not paths:
                raise ValueError(f"No illustrations for {uid}")
            image_records = []
            for path in paths:
                raw = archive.extractfile(path).read()
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                    image_records.append({"path": path, "sha256": hashlib.sha256(raw).hexdigest()})
            selected.append({"index": index, "char_uid": uid, "images": image_records})
    return selected


def describe(cloud, items, snapshot):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, device_map="cuda:0", torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    with tarfile.open(cloud / "seeing-voices_wuwa.tar") as archive:
        for item in items:
            images = []
            for record in item["images"]:
                raw = archive.extractfile(record["path"]).read()
                with Image.open(io.BytesIO(raw)) as image:
                    image = image.convert("RGB")
                    image.thumbnail((560, 560))
                    images.append(image)
            messages = [{"role": "user", "content":
                         [{"type": "image", "image": image} for image in images]
                         + [{"type": "text", "text": PROMPT}]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            trimmed = tokens[:, inputs["input_ids"].shape[-1]:]
            instruction = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
            if not instruction:
                raise RuntimeError(f"Empty voice instruction for {item['char_uid']}")
            item["description"] = instruction
            print(f"Description {item['index'] + 1}/{len(items)}: {instruction}", flush=True)
    del model, processor, inputs, tokens, trimmed
    gc.collect()
    torch.cuda.empty_cache()


def synthesize(items, snapshot, output):
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        snapshot, device_map="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True,
    )
    for item in items:
        torch.manual_seed(42)
        wavs, rate = model.generate_voice_design(
            text=TEXT, language="Japanese", instruct=item["description"],
            max_new_tokens=512,
        )
        target = output / f"b1_{item['index']}.wav"
        sf.write(target, wavs[0], rate)
        print(f"Synthesized {target.name}", flush=True)


def evaluate(output, b2_output):
    """Compute a pilot similarity check in the Qwen speaker embedding space."""
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel
    from qwen_seed_repro import MODEL, MODEL_REVISION
    from wuwa_baseline import extract, normalize

    descriptions = json.loads((output / "descriptions.json").read_text(encoding="utf-8"))
    with np.load(b2_output / "speaker_prototypes.npz", allow_pickle=False) as arrays:
        prototypes = dict(zip(arrays["keys"], torch.from_numpy(arrays["emb"])))
    snapshot = snapshot_download(repo_id=MODEL, revision=MODEL_REVISION, local_files_only=True)
    model = Qwen3TTSModel.from_pretrained(
        snapshot, device_map="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True,
    )
    rows = []
    for item in descriptions["items"]:
        index = item["index"]
        row = {"char_uid": item["char_uid"], "index": index}
        for method, folder in (("b1", output), ("oracle", b2_output), ("b2", b2_output)):
            path = folder / f"{method}_{index}.wav"
            if not path.is_file() and method != "b1":
                continue
            audio, rate = sf.read(path, dtype="float32")
            score = normalize(extract(model, audio, rate)) @ normalize(prototypes[item["char_uid"]])
            row[method] = {"qwen_cosine_to_prototype": float(score), "seconds": len(audio) / rate}
        rows.append(row)
    (output / "metrics.json").write_text(json.dumps({
        "metric": "cosine to Qwen character prototype; pilot only, not independent WavLM SECS",
        "items": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for method in ("b1", "oracle", "b2"):
        scores = [row[method]["qwen_cosine_to_prototype"] for row in rows if method in row]
        if scores:
            print(f"{method}: {len(scores)} audio files, mean cosine {np.mean(scores):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "evaluate"))
    parser.add_argument("--cloud", type=Path, default=default_cloud_path())
    parser.add_argument("--split-file", type=Path,
                        default=Path("runs/wuwa-baseline/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/wuwa-b1"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf-b1"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.action == "evaluate":
        evaluate(args.output, args.split_file.parent)
        return
    items = select_characters(args.cloud, args.split_file, args.limit)
    if not items:
        raise ValueError("Empty test set")
    print(f"Checked {len(items)} test characters; {sum(len(i['images']) for i in items)} images")
    if args.action == "check":
        return

    import torch
    from huggingface_hub import snapshot_download
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is required for this configuration")

    args.output.mkdir(parents=True, exist_ok=True)
    vlm = snapshot_download(repo_id=VLM, cache_dir=args.cache_dir, local_files_only=args.offline)
    tts = snapshot_download(repo_id=TTS, cache_dir=args.cache_dir, local_files_only=args.offline)
    describe(args.cloud, items, vlm)
    result = {
        "vlm": VLM, "vlm_revision": Path(vlm).name,
        "tts": TTS, "tts_revision": Path(tts).name,
        "prompt": PROMPT, "text": TEXT, "language": "Japanese",
        "seed": 42, "items": items,
    }
    (args.output / "descriptions.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    synthesize(items, tts, args.output)


if __name__ == "__main__":
    main()
