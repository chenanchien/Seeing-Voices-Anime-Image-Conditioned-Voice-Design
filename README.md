# Seeing Voices: Image-Conditioned Voice Design for Anime Characters

Can a model design a voice for an anime character just from its illustrations? We built a new dataset of **2,571 characters from 10 Japanese-voiced games (361 hours of voice lines, 11,418 official illustrations, 849 voice actors)**, kept CLIP and a zero-shot TTS (Qwen3-TTS) frozen, and trained only a small mapper from image embeddings to the TTS speaker embedding.

Course project for **10-423/623 Generative AI** at Carnegie Mellon University (Fall 2026), by Kevin Chien, Po-Wei Chang and Tianxiang Wang.

**Final report:** [docs/final_report.pdf](docs/final_report.pdf)

## TL;DR

- **Images carry coarse traits, little identity.** Every image-conditioned method matches the speaker's gender as often as the real voice embedding (96 to 98%) and recovers part of pitch (F0 correlation 0.70 to 0.77), but top-5 character retrieval is only 4 to 8%, against 40% for the real embedding.
- **Objective scores and listeners disagree.** MSE regression (B2) gets the highest speaker similarity, but its voices drift toward one "average voice". The contrastive mapper (M1) tells characters apart best, but collapses male voices to about 100 Hz.
- **The diffusion prior (M2) is the balanced option.** In a blind listening test it was rated as fitting the art about as well as regression (4.01 vs. 4.17 out of 5), with realistic variety for both genders.

```
character illustrations ─> CLIP ViT-L/14 (frozen) ─> mapper (trained: B2 / M1 / M2) ─> speaker embedding
                                                                                          │
                                         Japanese text ─> Qwen3-TTS (frozen) <────────────┘ ─> speech
```

| Method | SECS | Top-5 retrieval | Gender agreement | F0 corr. | Listener rating (1 to 5) |
|---|---|---|---|---|---|
| Oracle (real embedding) | 0.955 | 40.2% | 98.0% | 0.93 | |
| B1: VLM description + VoiceDesign | 0.905 | 4.7% | 98.4% | 0.70 | |
| B2: MSE regression | 0.905 | 4.3% | 96.0% | 0.72 | 4.17 |
| M1: actor-aware contrastive | 0.880 | 7.5% | 97.6% | 0.77 | 3.48 |
| M2: conditional diffusion prior | 0.886 | 4.3% | 97.2% | 0.73 | 4.01 |

254 test characters, character-disjoint split. SECS is speaker similarity from an independent verifier (WavLM-Base-Plus-SV). The listening test had two listeners from the team, so read those ratings as preliminary. Full tables and caveats are in the report.

## My contribution (Kevin Chien)

I built the **dataset, the embeddings, the evaluation framework and the listening test**: everything the three model tracks were trained and measured on.

- **Dataset.** One crawler adapter per game, a polite HTTP client (robots.txt, at least 1 s per host, backoff on 429/503), audio cleaning (mono, silence trim, -23 LUFS, 24 and 16 kHz), Whisper language checks and transcription for clips without text, deduplication, and voice actor merging across games.
- **Leak-free splits.** Outfits and cross-game versions of the same character are grouped with union-find over actor and name, so one character never lands in both train and test; splits are stratified by game and gender.
- **Shared evaluation.** One scorer re-embeds every method's audio the same way and reports SECS, a gap metric that punishes generic voices, retrieval, seen/unseen actors, gender, F0 and Whisper CER.
- **Listening test.** A blind web page for "fits the picture" ratings and voice-to-image matching, plus bootstrap analysis.

Teammates: **Po-Wei Chang** designed and trained M1 and every M2 version; **Tianxiang Wang** ran the Qwen3-TTS replication, the B1/B2 baselines and the per-clip speaker embeddings.

## Where to look

| Component | Files |
|---|---|
| Crawlers and HTTP client | `src/sources/<game>.py`, `src/common/http.py` |
| Audio cleaning and language check | `src/clean/audio.py`, `src/clean/langid.py`, `src/clean/finalize.py` |
| Character-grouped splits | `src/splits.py` |
| CLIP, WavLM-SV and Qwen speaker embeddings | `src/embed.py`, `src/embed_qwen.py` |
| Shared scorer (SECS, gap, retrieval, gender, F0, CER) | `src/evaluate.py` |
| Listening test page and analysis | `listening_test/` |
| Dataset statistics | `reports/summary.md`, `reports/<game>_stats.md` |
| M1 (contrastive mapper) and M2 (diffusion prior) | `src/methods/`, `scripts/train_m1.py`, `scripts/train_m2_v7.py` |
| B1/B2 baselines | `scripts/baselines/` |

## Data and usage

All audio and images belong to their publishers and were used only for non-commercial course research. **This repository holds code, configs, manifests and reports only; no audio or images are committed.** The pipeline below rebuilds the media locally from the original sources.

---

## Data pipeline (operator guide)

### Layout

```
configs/<game>.yaml        source URLs, rate limits, category rules
src/common/                polite HTTP client (robots.txt, per-host rate limit, retries), IO helpers
src/sources/<game>.py      one adapter per game → manifests/<game>_characters.jsonl, <game>_clips.jsonl
src/download.py            resumable downloader (skip existing, sha1 check, one worker per host)
src/clean/audio.py         mono, trim silence, -23 LUFS, 24 kHz + 16 kHz (16-bit FLAC, lossless)
src/clean/langid.py        Whisper small language check + ASR for missing text
src/clean/finalize.py      merge quality fields, exclusion flags, checksum dedup
src/clean/voice_actors.py  manifests/voice_actors.csv + cv_uid
src/report.py              reports/<game>_stats.md, reports/summary.md
src/embed.py               CLIP / SigLIP image and WavLM-SV speaker embeddings
src/embed_qwen.py          per-clip Qwen3-TTS speaker embeddings (GPU) for M2
src/extract_qwen_embeddings.py  Qwen character prototypes behind the baselines (Tianxiang)
scripts/aws_qwen_spk.sh    download from Delta + run embed_qwen on an AWS GPU machine
docs/sources/<game>.md     per-game source survey (URLs, structure, licence, size)
data/                      gitignored: raw/<game>/, processed/<game>/
```

### Setup

```bash
uv venv -p 3.12 && uv sync      # no ffmpeg needed (libsndfile decodes mp3)
```

### Pipeline (per game)

```bash
python -m src.sources.fgo --ids 1 2 11   # pilot on 3 characters (omit --ids for all)
# other adapters: src.sources.arknights --ids char_002_amiya ..., src.sources.bluearchive --names アル ...
python -m src.download fgo               # resumable; rerun after interruption
python -m src.clean.audio fgo
python -m src.clean.langid fgo           # MLX on Apple Silicon, faster-whisper elsewhere
python -m src.clean.finalize fgo
python -m src.clean.voice_actors         # all games
python -m src.report                     # all games
```

Every step is idempotent and caches its work, so steps can be rerun at any time. Rerunning an adapter rewrites the clip manifest without quality fields; rerun `finalize` afterwards to restore them.

### Qwen speaker embeddings (per clip)

M2 trains on the TTS's own speaker embedding of every usable clip (about 155K), not only on the
character prototypes in `data/embeddings/qwen-speaker-prototypes-10games-raw/`. `src.embed_qwen`
uses the same recipe as the prototypes (Qwen3-TTS-12Hz-1.7B-Base at the pinned revision, BF16,
one whole 24 kHz clip at a time, no padding / trimming / normalization) and keeps the native
scale (mean L2 norm ~17). Output: `data/embeddings/qwen-spk/<game>.npz` with `keys` (clip_uid)
and `emb` (float16, 2048-d, not normalized).

Audio comes from two places, and both are needed: `data/processed/<game>/wav24k/` (files) and the
share-package tars `seeing-voices_<game>.tar` (read in place, no unpacking). The script takes a
clip from disk if the file is there, else from the tar.

On Delta everything is under `/work/hdd/bjop/kchien` (read access for the team on request).
Download it to another machine (asks for the NCSA password + Duo; rerun to resume):

```bash
rsync -a --partial <user>@login.delta.ncsa.illinois.edu:/work/hdd/bjop/kchien/seeing-voices/ ~/seeing-voices/
rsync -a --partial <user>@login.delta.ncsa.illinois.edu:'/work/hdd/bjop/kchien/sv-share/seeing-voices_*.tar' ~/sv-share/
```

Then, on a machine with a CUDA GPU (one A10G is enough):

```bash
cd ~/seeing-voices
uv venv -p 3.12 && . .venv/bin/activate && uv pip install qwen-tts soundfile
python -m src.embed_qwen --list-missing --tars ~/sv-share   # every game must print "0 usable clips without audio"
python -m src.embed_qwen --check --tars ~/sv-share          # cosine ~1 and norm ratio ~1.0 against the prototypes
python -m src.embed_qwen --tars ~/sv-share                  # all clips; rerun to resume
```

`scripts/aws_qwen_spk.sh` does all of the above in one go (`DELTA_USER=<user> bash scripts/aws_qwen_spk.sh`).
`--out` writes somewhere other than `data/embeddings/qwen-spk/`; finished games are skipped and a
game in progress resumes from its last save (every 2,000 clips).

### Schema

`<game>_characters.jsonl`: one row per character. Fields: `char_uid` (`<game>:<source id>`), `game`, `name_ja/zh/en`, `gender` (female/male/other/unknown, taken from the source or a manual label and never inferred by a model), `gender_source`, `gender_alt`, `cv_name_ja`, `cv_name_zh`, `cv_uid`, `images[{path, kind: base|ascension|skin|other, outfit_name, source_url}]` (all outfits of a character, several images per character), `profile_texts[{lang, kind, condition, text, source_url}]` (official profile text kept verbatim; nothing is generated), `source_urls`.

`<game>_clips.jsonl`: one row per voice line.
- Source fields: `clip_uid`, `char_uid`, `outfit_name`, `category` (raw), `category_norm` (battle|daily|bond|system|other), `voice_scope` (character_vo|story; story dialogue only in the HF-based games), `condition`, `is_legacy`, `text_ja`, `text_zh`, `text_source` (wiki|gamedata|asr), `audio_path`, `audio_url`, `source_url`, `source_sha1`.
- Quality fields: `duration_sec`, `sample_rate`, `orig_sample_rate`, `loudness_lufs_orig`, `wav24_path`, `wav16_path`, `audio_sha1`, `duplicate_of`, `lang`, `lang_prob`, `exclude`, `exclude_reasons`.

Excluded clips stay in the manifest. Duration is not an exclusion reason (all lengths kept for now); `duration_flag` marks `short` (<1 s) and `long` (>15 s) for later filtering or splitting. Exclusion reasons: `battle_shout`, `non_japanese` (Whisper prob ≥ 0.5 on clips ≥ 2 s; ≥ 0.9 when the source text has kana), `nonverbal` (source text 台詞なし), `empty_audio`, `duplicate_audio`, `no_text`, `not_downloaded`, `no_audio_source`, `decode_error`.

### Crawling policy

- Structured APIs come first (Atlas export, MediaWiki `api.php`); HTML scraping is a last resort.
- robots.txt is checked for every host.
- Requests are rate-limited to ≥ 1 s per host and identified by a descriptive User-Agent.
- On 429/503 the client backs off and honours `Retry-After`.
- If a source needs a login, is blocked, or has unclear terms, we stop and document it rather than work around it.
