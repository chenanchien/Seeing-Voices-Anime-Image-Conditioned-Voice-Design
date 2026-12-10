"""Generate or score the standard Seed-TTS zero-shot splits with Qwen3-TTS.

On a networked Linux CUDA machine, use separate Python environments for
generation (install CUDA PyTorch, then qwen-tts) and scoring (install CUDA
PyTorch, the Seed-TTS scorer dependencies, and jiwer==3.0.5). Install SoX
and FFmpeg if required by the audio dependencies. Use Python 3.12 for
generation, as in the Qwen quickstart.

Download and extract the test set linked from:
https://github.com/BytedanceSpeech/seed-tts-eval
Clone that repository for its scoring code. Example commands:

  python qwen_seed_repro.py check seedtts_testset en
  python qwen_seed_repro.py generate seedtts_testset en --limit 5
  python qwen_seed_repro.py score seedtts_testset en --limit 5 --scorer seed-tts-eval
  python qwen_seed_repro.py generate seedtts_testset en
  python qwen_seed_repro.py score seedtts_testset en --scorer seed-tts-eval

Repeat with zh. Results go to runs/seed-tts/{en,zh}/{smoke-N,full}.
Compare full scores with Table 5: English WER 1.24%, Mandarin CER 0.77%
(the table calls both WER). https://arxiv.org/html/2601.15621v1
"""

import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys


MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
MODEL_REVISION = "dc3a91051aad39bf1f66d58cd89988b3b1084f0b"
SPLIT_SIZE = {"en": 1088, "zh": 2020}


def load_split(root, language, limit):
    manifest = root / language / "meta.lst"
    rows = []
    seen = set()
    for number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split("|")]
        if len(fields) not in (4, 5) or not all(fields[:4]):
            raise ValueError(f"{manifest}:{number}: invalid benchmark row")
        key, prompt, audio, target = fields[:4]
        if key in {".", ".."} or "/" in key or "\\" in key or key in seen:
            raise ValueError(f"{manifest}:{number}: invalid or duplicate ID {key!r}")
        seen.add(key)
        rows.append((key, prompt, manifest.parent / audio, target))

    expected = SPLIT_SIZE[language]
    if limit is None and len(rows) != expected:
        raise ValueError(f"Expected {expected} rows in {manifest}, found {len(rows)}")
    if limit is not None and limit > len(rows):
        raise ValueError(f"Requested {limit} rows, found {len(rows)}")
    selected = rows[:limit]
    for _, _, audio, _ in selected:
        if not audio.is_file():
            raise FileNotFoundError(audio)
    return selected


def generate(rows, output, attention, seed):
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Generation requires CUDA with native bfloat16 support")
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "model": MODEL, "revision": MODEL_REVISION,
        "qwen_tts": importlib.metadata.version("qwen-tts"),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "attention": attention, "dtype": "bfloat16", "seed": seed,
        "language": "auto", "max_new_tokens": 2048, "x_vector_only_mode": False,
    }
    config_path = output / "generation.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Generation settings changed. Use a new --output-root.")
    elif any(output.glob("*.wav")):
        raise ValueError("Output directory has WAVs with unknown settings.")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    # Qwen 0.1.1 can resolve nested tokenizer and processor files from main
    # when passed a Hub ID, even if the model revision was explicitly pinned.
    snapshot = snapshot_download(repo_id=MODEL, revision=MODEL_REVISION)
    model = Qwen3TTSModel.from_pretrained(
        snapshot, local_files_only=True, device_map="cuda:0",
        dtype=torch.bfloat16, attn_implementation=attention,
    )
    for index, (key, prompt, audio, target) in enumerate(rows, 1):
        destination = output / f"{key}.wav"
        if destination.is_file():
            continue
        torch.manual_seed(seed + index - 1)
        wavs, sample_rate = model.generate_voice_clone(
            text=target, language="auto", ref_audio=str(audio), ref_text=prompt,
            x_vector_only_mode=False, max_new_tokens=2048,
        )
        temporary = destination.with_suffix(".tmp")
        sf.write(temporary, wavs[0], sample_rate, format="WAV", subtype="PCM_16")
        temporary.replace(destination)
        print(f"{index}/{len(rows)} {destination.name}", flush=True)


def score(rows, output, language, scorer):
    for script in ("run_wer.py", "average_wer.py"):
        if not (scorer / script).is_file():
            raise FileNotFoundError(scorer / script)
    manifest_lines = []
    for key, _, _, target in rows:
        audio = output / f"{key}.wav"
        if not audio.is_file():
            raise FileNotFoundError(audio)
        if "|" in str(audio):
            raise ValueError("Scoring paths cannot contain a pipe.")
        manifest_lines.append(f"{audio}|{target}\n")
    manifest = output / "score-input.lst"
    per_item = output / "score-items.txt"
    summary = output / "score-summary.txt"
    manifest.write_text("".join(manifest_lines), encoding="utf-8")
    subprocess.run(
        [sys.executable, "-X", "utf8", "run_wer.py", str(manifest), str(per_item), language],
        cwd=scorer, check=True,
    )
    scored = len(per_item.read_text(encoding="utf-8").splitlines())
    if scored != len(rows):
        raise RuntimeError(f"Expected {len(rows)} scores, found {scored}")
    subprocess.run(
        [sys.executable, "-X", "utf8", "average_wer.py", str(per_item), str(summary)],
        cwd=scorer, check=True,
    )
    print(f"Scored {scored} items. Summary: {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("check", "generate", "score"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("language", choices=SPLIT_SIZE)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-root", type=Path, default=Path("runs/seed-tts"))
    parser.add_argument("--scorer", type=Path)
    parser.add_argument("--attention", choices=("sdpa", "flash_attention_2"), default="sdpa")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.action == "score" and args.scorer is None:
        parser.error("score requires --scorer pointing to BytedanceSpeech/seed-tts-eval")

    subset = "full" if args.limit is None else f"smoke-{args.limit}"
    output = args.output_root.resolve() / args.language / subset
    rows = load_split(args.dataset.resolve(), args.language, args.limit)
    print(f"{args.language}/{subset}: {len(rows)} manifest rows and reference WAV paths checked")
    if args.action == "generate":
        generate(rows, output, args.attention, args.seed)
    elif args.action == "score":
        score(rows, output, args.language, args.scorer.resolve())


if __name__ == "__main__":
    main()
