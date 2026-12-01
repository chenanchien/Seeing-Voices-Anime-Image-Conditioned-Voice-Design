"""Freeze image-only V7 predictions and an audited full-test WavLM gallery."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.methods.evaluation.m1_end_to_end import archive, digest, read_splits, save_archive, unit, write_json
from src.methods.data.prototype_builder import is_valid_clip
from src.methods.m2.v7 import load_v7
from src.methods.m2.v7_data import CharacterDataV7
from src.methods.m2.v7_evaluation import PairedSamplingV7
from src.methods.tts.prompts import load_tts_prompts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('outputs/m2/m2-v7/audio-eval-bundle'))
    p.add_argument('--checkpoint', type=Path, default=Path('outputs/m2/m2-v7/sampling-review/checkpoint.pt'))
    args = p.parse_args()
    torch.set_num_threads(4)
    selection = json.loads(Path('outputs/m2/m2-v7/sampling-review/selection.json').read_text(encoding='utf-8'))
    if digest(args.checkpoint) != selection['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from frozen validation selection')
    model, diffusion, checkpoint = load_v7(args.checkpoint, 'cpu')
    directory = Path('data/m2-v7')
    if digest(directory/'manifest.json') != checkpoint['data_manifest_sha256']:
        raise ValueError('Training data audit changed')
    dataset = CharacterDataV7(directory, 'test')
    audit = dataset.manifest['source_audit']
    for name, expected in audit['input_sha256'].items():
        if digest(name) != expected:
            raise ValueError('Training source changed: ' + name)
    splits = read_splits('splits/main.csv')
    keys = dataset.keys
    if set(keys) != {k for k,r in splits.items() if r['split']=='test'}:
        raise ValueError('Prepared test does not cover the entire original test split')
    # Reconstruct reference eligibility exactly as the existing M1 audio evaluator.
    assets = defaultdict(set)
    candidates = defaultdict(list)
    references, names, hashes = {}, {}, {}
    for game in sorted({r['game'] for r in splits.values()}):
        cp = Path('manifests')/f'{game}_clips.jsonl'
        clips = [json.loads(line) for line in cp.read_text(encoding='utf-8').splitlines() if line.strip()]
        if len({c['clip_uid'] for c in clips}) != len(clips):
            raise ValueError('Duplicate clip identity')
        for c in clips:
            uid = c['char_uid']
            if uid in splits:
                for field in ('audio_sha1','wav16_path'):
                    if c.get(field): assets[(field,c[field])].add(splits[uid]['split'])
            if uid in keys and is_valid_clip(c) and not c.get('duplicate_of'):
                candidates[uid].append(c)
        vp = Path('data/embeddings/wavlm-sv')/f'{game}.npz'
        voices = archive(vp,512)
        hashes[str(vp)] = digest(vp)
        for uid in keys:
            if splits[uid]['game'] == game:
                for c in candidates[uid]:
                    if c['clip_uid'] not in voices:
                        raise ValueError('Missing WavLM reference: '+c['clip_uid'])
                    references[c['clip_uid']] = voices[c['clip_uid']]
        chars = Path('manifests')/f'{game}_characters.jsonl'
        for line in chars.read_text(encoding='utf-8').splitlines():
            if line.strip():
                c=json.loads(line)
                if c['char_uid'] in keys:
                    names[c['char_uid']]={'name':c.get('name_zh') or c.get('name_ja') or c['char_uid'], 'source_urls':c.get('source_urls',[])}
    groundtruth, clip_ids, excluded = [], {}, []
    for uid in keys:
        ids=[]
        for c in candidates[uid]:
            if any(len(assets[(f,c[f])])>1 for f in ('audio_sha1','wav16_path') if c.get(f)):
                excluded.append(c['clip_uid'])
            else: ids.append(c['clip_uid'])
        if not ids: raise ValueError('Missing reference coverage: '+uid)
        clip_ids[uid]=sorted(ids)
        groundtruth.append(unit(unit(np.stack([references[cid] for cid in sorted(ids)])).mean(0)))
    # Fixed validation-selected sampler. Never select seeds using test scores.
    seed=101
    steps=int(selection['summary']['steps'])
    diffusion.eta=float(selection['summary']['eta'])
    cfg=float(selection['summary']['cfg_scale'])
    noise=torch.stack([torch.randn(2048,generator=torch.Generator().manual_seed(int(hashlib.sha256(f'{seed}:{uid}'.encode()).hexdigest()[:8],16))) for uid in keys])
    predictions=[]
    sampler=PairedSamplingV7(diffusion)
    with torch.inference_mode():
        for start in range(0,len(keys),64):
            predictions.append(sampler.sample(model,dataset.images[start:start+64],initial_noise=noise[start:start+64],steps=steps,cfg_scale=cfg).cpu().numpy())
    predictions=np.concatenate(predictions)
    if predictions.shape!=(len(keys),2048): raise ValueError('Qwen space mismatch')
    unit(predictions)
    args.output.mkdir(parents=True,exist_ok=True)
    save_archive(args.output/'predictions.npz',keys,predictions)
    save_archive(args.output/'groundtruth.npz',keys,np.stack(groundtruth))
    train_actors=set(dataset.manifest['train_actor_ids'])
    for uid in keys:
        actors=set(filter(None,splits[uid].get('cv_uids','').split('|')))
        splits[uid]['actor_seen']='unknown' if not actors else 'seen' if actors & train_actors else 'unseen'
    metadata={'schema':1,'method':'M2 V7 image-conditioned diffusion','sample_count':1,'diffusion_seed':seed,
              'steps':steps,'eta':diffusion.eta,'cfg_scale':cfg,'checkpoint_sha256':digest(args.checkpoint),
              'data_manifest_sha256':checkpoint['data_manifest_sha256'],'validation_gate_passed':selection['summary']['gate']['passed'],
              'test_total':len(keys),'splits':{k:splits[k] for k in keys},'characters':names,
              'prompts':load_tts_prompts(Path('src/methods/config/tts_eval_prompts.json')),
              'groundtruth_clip_ids':clip_ids,'excluded_cross_split_audio':excluded,
              'input_sha256':dict(audit['input_sha256'],**hashes),
              'prepared_image_policy':'Training-audited V7 mean CLIP-L14 images, shared-image exclusions preserved',
              'reference_policy':'Existing M1 valid Japanese nonbattle nonshout clips, no duplicates/cross-split audio; unit mean of unit cached WavLM clips',
              'reference_limitation':'Legacy WavLM caches lack model revision/preprocessing metadata; defaults assumed, not independently proven',
              'files':{name:digest(args.output/name) for name in ('predictions.npz','groundtruth.npz')}}
    write_json(args.output/'bundle.json',metadata)
    print(f'Prepared {len(keys)} test characters, {len(metadata["prompts"])} prompts, K=1',flush=True)


if __name__=='__main__': main()
