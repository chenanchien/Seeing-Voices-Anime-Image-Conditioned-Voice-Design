"""Paired validation-only sampler comparison with a frozen checkpoint."""
import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from src.methods.m2.v7 import load_v7
from src.methods.m2.v7_data import CharacterDataV7, sha256, write_json
from src.methods.m2.v7_evaluation import evaluate_v7, quality_gate_v7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data/m2-v7'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / 'checkpoint.pt'
    checkpoint_hash = sha256(args.checkpoint)
    if frozen.exists() and sha256(frozen) != checkpoint_hash:
        raise ValueError('Checkpoint changed; choose a new review directory')
    if not frozen.exists():
        shutil.copyfile(args.checkpoint, frozen)
    model, diffusion, checkpoint = load_v7(frozen, 'cpu')
    data_hash = sha256(args.data_dir / 'manifest.json')
    if checkpoint['data_manifest_sha256'] != data_hash:
        raise ValueError('Data differs from checkpoint')
    dataset = CharacterDataV7(args.data_dir, 'val')
    config = checkpoint['config']['evaluation']
    settings = {'checkpoint_sha256': checkpoint_hash, 'epoch': checkpoint['epoch'],
                'data_manifest_sha256': data_hash, 'seeds': [101, 202, 303], 'cfg_scale': 1.,
                'split': 'val', 'torch_version': str(torch.__version__),
                'etas': [1., .5, 0.], 'steps': [50, 100],
                'selection_rule': 'Prefer gate-passing trials with centered cosine >= baseline-0.01, R1 >= baseline-0.01, R5 >= baseline-0.02; maximize original validation selection score; otherwise keep baseline if no safe improvement.'}
    for name in ('v7.py', 'v7_evaluation.py', 'v6_evaluation.py'):
        settings[name + '_sha256'] = sha256(Path('src/methods/m2') / name)
    run_path = output / 'run.json'
    if run_path.exists() and json.loads(run_path.read_text(encoding='utf-8')) != settings:
        raise ValueError('Review configuration changed')
    write_json(run_path, settings)
    results = []
    for steps in settings['steps']:
        for eta in settings['etas']:
            name = f'eta_{eta:g}_steps_{steps}'
            folder = output / name
            folder.mkdir(exist_ok=True)
            summary_path = folder / 'summary.json'
            if summary_path.exists() and (folder / 'val.npz').exists() and (folder / 'per_character.csv').exists():
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                print(f'Resumed completed trial {name}', flush=True)
            else:
                print(f'START {name}', flush=True)
                started = time.monotonic()
                diffusion.eta = eta
                summary, rows, generated = evaluate_v7(model, diffusion, dataset, settings['seeds'], steps, 64, 1.)
                summary['gate'] = quality_gate_v7(summary, config['thresholds'])
                summary['checkpoint_sha256'] = checkpoint_hash
                summary['elapsed_seconds'] = time.monotonic() - started
                np.savez_compressed(folder / 'val.npz', keys=np.tile(dataset.keys, 3),
                                    emb=generated.reshape(-1, model.speaker_dim),
                                    sample_ids=np.repeat(np.arange(3), len(dataset)),
                                    seeds=np.repeat(settings['seeds'], len(dataset)))
                with (folder / 'per_character.csv').open('w', newline='', encoding='utf-8-sig') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                write_json(summary_path, summary)
                print(f"DONE {name}: centered={summary['centered_cosine']:.5f}, residual_error={summary['residual_norm_mape']:.5f}, r1={summary['r1']:.5f}, passed={summary['gate']['passed']}", flush=True)
            summary['trial'] = name
            results.append(summary)
            write_json(output / 'comparison.json', results)
    baseline = results[0]
    def score(row):
        return row['centered_cosine'] + .1 * row['mrr'] - .1 * row['raw_norm_mape'] - .1 * row['residual_norm_mape']
    safe = [r for r in results if r['centered_cosine'] >= baseline['centered_cosine'] - .01
            and r['r1'] >= baseline['r1'] - .01 and r['r5'] >= baseline['r5'] - .02]
    passing = [r for r in safe if r['gate']['passed']]
    if passing:
        selected = max(passing, key=score)
        reason = 'Highest validation selection score among non-inferior, gate-passing trials'
    else:
        improvements = [r for r in safe if r['residual_norm_mape'] < baseline['residual_norm_mape'] and score(r) > score(baseline)
                        and all(v for k, v in r['gate']['checks'].items() if k != 'residual_norm')]
        selected = max(improvements, key=score) if improvements else baseline
        reason = 'Diagnostic candidate only; no non-inferior trial passed all gates'
    write_json(output / 'selection.json', {'trial': selected['trial'], 'reason': reason, 'summary': selected,
                                          'baseline': baseline['trial'], 'checkpoint_sha256': checkpoint_hash})
    fields = ['trial', 'centered_cosine', 'shuffle_gap', 'unconditional_gap', 'r1', 'r5', 'raw_norm_mape', 'residual_norm_mape', 'diversity_variance_ratio_median']
    with (output / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in results)
    print('SELECTED ' + selected['trial'], flush=True)


if __name__ == '__main__':
    main()
