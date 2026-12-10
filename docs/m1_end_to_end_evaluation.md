# M1 full-test audio evaluation

Run from the repository root. The entry point is `scripts.m1_evaluate_wavlm_secs`.
The default checkpoint is `outputs/m1-v2/best.pt` (raw Qwen regression), not the
older M1 checkpoint. Checkpoint metadata must declare CLIP-L14, Qwen-speaker,
768→1024→2048, `normalize_output: false`, and `splits/main.csv`.
The existing M1 loader and Qwen Base speaker-only interface are reused;
ground-truth audio/vectors never condition synthesis. No norm calibration is used.
At generation time the native Qwen encoder dimension must also equal 2048.

## Commands (PowerShell)

Inspect all inputs without loading Qwen or WavLM weights:

```powershell
.\.venv\Scripts\python.exe -m scripts.m1_evaluate_wavlm_secs --stage prepare
```

Run the full pipeline in the existing TTS environment (requires torch, numpy,
pandas, soundfile, soxr, Pillow, PyYAML, transformers and qwen-tts):

```powershell
.\.venv-tts\Scripts\python.exe -m scripts.m1_evaluate_wavlm_secs --stage all --device cpu --seed 42
```

Use `--device cuda` on a CUDA-enabled environment. `--stage generate` and
`--stage evaluate` separate synthesis and scoring. All stages repeat the input
audit. `--root` selects the data repository; relative checkpoint, prompt and
output paths are relative to that root. An absolute `--output-dir` is supported.
Defaults use the first five prompts from `src/methods/config/tts_eval_prompts.json`;
`--num-prompts 0` uses all. Every character receives identical Japanese text.

## Coverage and leakage

Every `test` row in `splits/main.csv` is required. No `limit`, implicit Qwen
prototype availability filter, or silent character exclusion is applied.
Missing image/WavLM coverage or multi-voice test characters block the run and
are listed in `preflight.json`. Image pooling follows the existing deterministic
mean-image loader, including its shared-image mapping rules.

Duplicate IDs and cross-split character groups are rejected. Cross-split shared
image keys involving test block evaluation and are recorded with both character
IDs. Train/validation-only image sharing is disclosed in the audit and summary;
it can affect checkpoint selection but does not overlap test images. Test
reference clips sharing an audio hash or wav16 path with another split are
excluded and recorded. These checks cannot prove absence of perceptual duplicates
with different paths/hashes. The checkpoint does not contain a training-time
split hash, so historical training membership cannot be proven retroactively;
the report explicitly records that limitation. Never edit the split alone and
claim that an already trained checkpoint has become leakage-free.

WavLM ground truth is joined using manifest `clip_uid` → `char_uid`, preserving
game prefixes. It uses all cached, valid Japanese, non-battle, non-shout,
non-duplicate clips remaining after the cross-split check. Missing cached
eligible clips block the run instead of silently changing prototype coverage.
Each clip is normalized, then its character mean is normalized. Cached archives
are expected to come from the existing `src.embed speaker --model wavlm-sv`
defaults: `microsoft/wavlm-base-plus-sv`, 16 kHz, first 15 seconds, repeat clips
shorter than one second, unit x-vector stored as float16. Legacy archives have
no model-revision/preprocessing metadata: verify their origin if they were
generated with non-default arguments. Re-extract them consistently if uncertain.
Generated WAV extraction reuses `src.embed` model mapping, short-clip rule and
storage normalization, with mono conversion and soxr resampling to 16 kHz.
Inference uses one generated clip at a time; historical ground truth used
duration-batched inference, so minor floating-point differences are possible.

## Resume and reproducibility

Rerun the same command. Each character/prompt seed derives from SHA-256 of the
global seed, full character ID and prompt ID, so skipping earlier WAVs does not
change later seeds. WAVs are written through a temporary file. A sidecar records
text, identity, seed, settings signature and WAV SHA-256. Only matching, readable,
finite, nonempty/non-silent audio is reused; damaged or untracked WAVs regenerate.
Per-WAV WavLM caches also verify WAV hashes and runtime settings.

Changes to inputs, prompts, checkpoint, implementation, device, batch size or
generation parameters require a new output directory. Runtime package versions
are pinned in `runtime.json` after preparation. Seeds do not guarantee bitwise
equality across hardware, library builds or upstream model revisions. The Qwen
and WavLM model IDs follow the existing interfaces; upstream revisions are not
pinned by those interfaces. Use a fixed local model cache for reproducible runs.
Run only one writer per output directory.

## Outputs and metrics

Under `outputs/m1/evaluation/`:

- `preflight.json`: full coverage, reference clip IDs, excluded audio, shared
  images, checkpoint configuration and input hashes.
- `evaluation_config.json`, `runtime.json`: reproducibility settings.
- `predicted_qwen_embeddings.npz`: raw native predictions (`keys`, `emb`).
- `wav/<character-hash>/<prompt-id>.wav`, `.json`, `.wavlm.npz`: resumable artifacts.
- `groundtruth_wavlm_embeddings.npz`, `generated_wavlm_embeddings.npz`: aligned
  character IDs with unit 512D prototypes (`keys`, `emb`).
- `per_character_results.csv`: identity, actors, seen/unseen, cosine, retrieval
  rank, R@1/R@5 flags, reciprocal rank, actor rank, retrieved identity, clip counts
  and a JSON list of WAV paths.
- `summary.json`: macro character cosine mean/std, R@1, R@5, MRR, actor-aware
  R@1/R@5, seen/unseen breakdown, coverage and methodology.

Generated prompt embeddings are unit-normalized, averaged per character, and
normalized again. Retrieval always uses the full test gallery, including for
seen/unseen query breakdowns. Exact cosine ties receive the worst tied rank;
the displayed retrieved ID uses deterministic gallery order. Actor metrics
accept any gallery character sharing a nonempty actor ID. Main splits permit
seen actors across splits; this is reported rather than claimed actor-disjoint.
No result summary is produced until all required WAVs and characters succeed.
