"""Generate a small reproducible listening set after validation sampler selection."""
import argparse
import csv
import hashlib
import html
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.methods.m2.v6_data import sha256, write_json


def load_archive(path):
    with np.load(path, allow_pickle=False) as data:
        keys, emb, seeds = data['keys'].astype(str), data['emb'].astype(np.float32), data['seeds']
    selected = seeds == 101  # Preselected first seed, never best-of-k selection.
    if not selected.any() or len(set(keys[selected])) != int(selected.sum()):
        raise ValueError('Archive must contain unique characters at seed 101')
    return dict(zip(keys[selected].tolist(), emb[selected]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-dir', type=Path, default=Path('outputs/m2/m2-v7/sampling-review'))
    parser.add_argument('--data-dir', type=Path, default=Path('data/m2-v7'))
    parser.add_argument('--model-path', default=None)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = Path.cwd()
    selection = json.loads((args.review_dir / 'selection.json').read_text(encoding='utf-8'))
    output = args.review_dir / 'listening'
    output.mkdir(parents=True, exist_ok=True)
    chosen_path = args.review_dir / selection['trial'] / 'val.npz'
    baseline_path = args.review_dir / selection['baseline'] / 'val.npz'
    chosen, baseline = load_archive(chosen_path), load_archive(baseline_path)
    with np.load(args.data_dir / 'val.npz', allow_pickle=False) as data:
        targets = dict(zip(data['keys'].astype(str).tolist(), data['targets'].astype(np.float32)))
    with Path('splits/main.csv').open(encoding='utf-8-sig') as stream:
        splits = {r['char_uid']: r for r in csv.DictReader(stream)}
    # Identity selection is independent of similarity scores: fixed hash order,
    # gender coverage, different games where possible.
    order = sorted(set(chosen) & set(baseline) & set(targets), key=lambda uid: hashlib.sha256(('v7-listening-v1:' + uid).encode()).hexdigest())
    ids = []
    for gender in ('female', 'male', 'female'):
        candidates = [uid for uid in order if uid not in ids and splits[uid]['gender'] == gender
                      and splits[uid]['game'] not in {splits[k]['game'] for k in ids}]
        if not candidates:
            candidates = [uid for uid in order if uid not in ids]
        if candidates:
            ids.append(candidates[0])
    if len(ids) != 3:
        raise ValueError('Need three validation characters for listening')
    characters = {}
    for game in {splits[uid]['game'] for uid in ids}:
        with (Path('manifests') / f'{game}_characters.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    c = json.loads(line)
                    if c['char_uid'] in ids:
                        characters[c['char_uid']] = c
    prompts = json.loads(Path('src/methods/config/tts_eval_prompts.json').read_text(encoding='utf-8'))
    prompt = next(p for p in prompts if p['id'] == 'p02')
    settings = {'characters': ids, 'prompt': prompt, 'language': 'Japanese', 'diffusion_seed': 101,
                'max_new_tokens': 256, 'checkpoint_sha256': selection['checkpoint_sha256'],
                'selected_trial': selection['trial'], 'baseline_trial': selection['baseline'],
                'selected_archive_sha256': sha256(chosen_path), 'baseline_archive_sha256': sha256(baseline_path),
                'target_archive_sha256': sha256(args.data_dir / 'val.npz'), 'calibration': None,
                'tts_model': args.model_path or 'Qwen/Qwen3-TTS-12Hz-1.7B-Base',
                'selection_method': 'Fixed hash, gender coverage and different games; no ranking by generation scores'}
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != settings:
        raise ValueError('Listening settings changed; preserve prior review and choose a new directory')
    write_json(config_path, settings)
    tasks = []
    for number, uid in enumerate(ids, 1):
        seed = int(hashlib.sha256(('tts-review:' + uid).encode()).hexdigest()[:8], 16)
        variants = ['baseline', 'selected', 'oracle']
        random.Random(seed).shuffle(variants)
        for letter, variant in zip('ABC', variants):
            embedding = {'baseline': baseline, 'selected': chosen, 'oracle': targets}[variant][uid]
            if embedding.shape != (2048,) or not np.isfinite(embedding).all():
                raise ValueError('Invalid Qwen speaker vector')
            path = output / f'character_{number:02d}_{letter}.wav'
            tasks.append({'uid': uid, 'number': number, 'letter': letter, 'variant': variant,
                          'seed': seed, 'path': path, 'embedding': embedding})
    tts = None
    manifest = []
    for task in tasks:
        path = task['path']
        signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode() + task['embedding'].tobytes() + str(task['seed']).encode()).hexdigest()
        sidecar = path.with_suffix('.json')
        reuse = False
        if path.is_file() and sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding='utf-8'))
            reuse = metadata.get('signature') == signature and metadata.get('wav_sha256') == sha256(path)
        if not reuse:
            if tts is None:
                from src.methods.tts.qwen_inference import QwenSpeakerInference
                print('Loading cached Qwen model', flush=True)
                tts = QwenSpeakerInference(model_name=settings['tts_model'], device='cpu')
                if tts.tts.model.config.speaker_encoder_config.enc_dim != 2048:
                    raise ValueError('Native Qwen speaker interface mismatch')
            random.seed(task['seed'])
            np.random.seed(task['seed'])
            torch.manual_seed(task['seed'])
            temporary = path.with_name(path.stem + '.partial.wav')
            print(f"SYNTHESIZING {task['uid']} / {task['letter']} ({task['variant']})", flush=True)
            started = time.monotonic()
            tts.generate(task['embedding'], prompt['text'], temporary, language='Japanese',
                         prototype_path=None, max_new_tokens=256)
            waveform, rate = sf.read(temporary, dtype='float32')
            if not len(waveform) or not np.isfinite(waveform).all() or np.max(np.abs(waveform)) < 1e-6:
                raise ValueError('Generated audio is empty, silent or nonfinite')
            temporary.replace(path)
            metadata = {'signature': signature, 'wav_sha256': sha256(path), 'duration_seconds': len(waveform) / rate,
                        'sample_rate': rate, 'peak': float(np.max(np.abs(waveform))),
                        'clipping_fraction': float(np.mean(np.abs(waveform) >= .999)),
                        'generation_seconds': time.monotonic() - started, 'possibly_token_limited': len(waveform) / rate >= 20}
            write_json(sidecar, metadata)
            print(f"SAVED {path} ({metadata['duration_seconds']:.2f}s audio, {metadata['generation_seconds']:.1f}s generation)", flush=True)
        manifest.append({k: str(v) if isinstance(v, Path) else v for k, v in task.items() if k != 'embedding'} | metadata)
        write_json(output / 'audio_manifest.json', manifest)
        # Publish the page after every successful WAV, so partial work is usable.
        cards = []
        for number, uid in enumerate(ids, 1):
            c = characters.get(uid, {})
            name = c.get('name_zh') or c.get('name_ja') or uid
            sources = c.get('source_urls') or []
            source = f'<a href="{html.escape(sources[0], quote=True)}">角色資料</a>' if sources else ''
            samples = [r for r in manifest if r['uid'] == uid
                       and not (selection['trial'] == selection['baseline'] and r['variant'] == 'baseline')]
            controls = ''.join(f'<p>{letter} · {r["duration_seconds"]:.1f} 秒</p><audio controls preload="none" src="{Path(r["path"]).name}"></audio>' for letter, r in zip('ABC', samples))
            mapping = '；'.join(f'{letter} = ' + {'baseline': '原始採樣設定', 'selected': 'V7 圖片預測條件', 'oracle': '真實角色 prototype 條件合成（非真實錄音）'}[r['variant']] for letter, r in zip('ABC', samples))
            cards.append(f'<section><h2>{number}. {html.escape(name)}</h2><p>{html.escape(uid)} · {source}</p>{controls}<details><summary>聽完再揭曉條件</summary>{html.escape(mapping)}</details></section>')
        page = '<!doctype html><meta charset="utf-8"><title>V7 語音比較</title><style>body{font:18px system-ui;max-width:900px;margin:40px auto;padding:20px;background:#f5f6fa}section{background:white;padding:24px;margin:24px 0;border-radius:14px}audio{width:100%}summary{cursor:pointer;margin-top:24px}</style>'
        page += '<h1>V7 語音比較</h1><p>先聽音訊，再展開條件。請比較角色適合度、自然度、清晰度與是否有怪聲。這些都是合成音訊；oracle 也不是真實錄音。</p>'
        if selection['trial'] == selection['baseline']:
            page += '<p>採樣比較未找到通過全部門檻的改善設定，目前保留原設定。每個角色呈現兩種不同條件；相同設定的重複檔案不列入比較。</p>'
        page += '<p>統一文本：' + html.escape(prompt['text']) + '</p>' + ''.join(cards)
        (output / 'index.html').write_text(page, encoding='utf-8')
    print('LISTENING REVIEW COMPLETE: ' + str(output / 'index.html'), flush=True)


if __name__ == '__main__':
    main()
