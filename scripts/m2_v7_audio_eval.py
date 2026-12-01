"""Resumable frozen V7 test predictions -> Qwen WAV -> WavLM SECS/retrieval."""
import argparse
import csv
import gc
import html
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.methods.evaluation.m1_end_to_end import (
    archive, digest, fingerprint, reusable_wav, save_archive, score,
    seed_everything, task_seed, unit, valid_audio, write_json,
)


class PortableWavLM:
    """Matches src.embed wavlm-sv defaults without importing Unix-only CLI I/O."""
    def __init__(self, device, model_path):
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.device=device
        self.fe=AutoFeatureExtractor.from_pretrained(model_path)
        self.model=WavLMForXVector.from_pretrained(model_path).eval().to(device)

    @torch.inference_mode()
    def encode(self,path):
        import soxr
        x,sr=sf.read(path,dtype='float32',always_2d=True)
        if not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid audio')
        x=x.mean(1)
        if sr!=16000: x=soxr.resample(x,sr,16000)
        x=x[:240000]
        if len(x)<16000: x=np.tile(x,-(-16000//len(x)))[:16000]
        inputs=self.fe([x],sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt').to(self.device)
        # Historical archives store normalized x-vectors in float16.
        v=torch.nn.functional.normalize(self.model(**inputs).embeddings.float(),dim=-1).cpu().numpy().astype(np.float16)[0].astype(np.float32)
        if v.shape!=(512,): raise ValueError('Unexpected WavLM dimension')
        return unit(v)


def page(output,metadata,records):
    cards=[]
    for uid in dict.fromkeys(r['char_uid'] for r in records):
        name=metadata['characters'].get(uid,{}).get('name',uid)
        audios=[]
        for r in records:
            if r['char_uid']==uid:
                relative=Path(r['wav']).relative_to(output).as_posix()
                audios.append(f'<p>{html.escape(r["prompt"]["id"])}: {html.escape(r["prompt"]["text"])}</p><audio controls preload="none" src="{relative}"></audio>')
        cards.append(f'<section><h2>{html.escape(name)} ({html.escape(uid)})</h2>'+''.join(audios)+'</section>')
    text='<!doctype html><meta charset="utf-8"><title>V7 聲線穩定度</title><style>body{font:18px system-ui;max-width:900px;margin:32px auto;padding:16px}audio{width:100%}section{padding:20px;background:#f3f5fa}</style><h1>V7 聲線穩定度</h1><p>同一角色五句共用同一個圖片預測 speaker embedding，無真實聲音條件、無 norm 校正。請比較音色、音高、自然度與是否漏字。TTS seed 依句子固定；不重新抽 diffusion 聲線。</p>'
    (output/'index.html').write_text(text+''.join(cards),encoding='utf-8')


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=Path('outputs/m2/m2-v7/audio-eval-bundle'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--character',help='Diagnostic subset only; never publishes a full-test summary')
    p.add_argument('--stage',choices=['generate','evaluate','all'],default='all')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--qwen-model',default='Qwen/Qwen3-TTS-12Hz-1.7B-Base')
    p.add_argument('--wavlm-model',default='microsoft/wavlm-base-plus-sv')
    p.add_argument('--max-new-tokens',type=int,default=1024)
    args=p.parse_args()
    if args.threads<1 or args.max_new_tokens<1: p.error('Invalid limits')
    torch.set_num_threads(args.threads)
    if args.device=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA unavailable')
    metadata=json.loads((args.bundle/'bundle.json').read_text(encoding='utf-8'))
    for name,expected in metadata['files'].items():
        if digest(args.bundle/name)!=expected: raise ValueError('Bundle archive changed')
    predictions=archive(args.bundle/'predictions.npz',2048)
    references=archive(args.bundle/'groundtruth.npz',512)
    keys=list(predictions)
    if set(keys)!=set(references) or set(keys)!=set(metadata['splits']) or len(keys)!=metadata['test_total']:
        raise ValueError('Incomplete or misaligned gallery')
    selected=[args.character] if args.character else keys
    if any(k not in keys for k in selected): raise ValueError('Unknown test character')
    args.output.mkdir(parents=True,exist_ok=True)
    runtime={name:importlib.metadata.version(name) for name in ('torch','numpy','transformers','qwen-tts','soundfile','soxr')}
    settings={'bundle_sha256':digest(args.bundle/'bundle.json'),'characters':selected,'device':args.device,
              'runtime':runtime,'threads':args.threads,'seed':42,'max_new_tokens':args.max_new_tokens,
              'qwen_model':args.qwen_model,'wavlm_model':args.wavlm_model,'calibration':None,
              'implementation_sha256':{name:digest(Path(__file__).resolve().parents[1]/name) for name in ('scripts/m2_v7_audio_eval.py','src/methods/evaluation/m1_end_to_end.py','src/methods/tts/qwen_inference.py','src/methods/tts/speaker_embedding.py')}}
    config=args.output/'config.json'
    if config.exists() and json.loads(config.read_text(encoding='utf-8'))!=settings:
        raise ValueError('Settings changed; use a new output folder')
    write_json(config,settings)
    write_json(args.output/'progress.json',{'status':'running','stage':args.stage,'characters':len(selected),'expected_wavs':len(selected)*len(metadata['prompts'])})
    records=[]; tts=None
    for uid in selected:
        vector=predictions[uid]  # Same exact vector for all five texts.
        for prompt in metadata['prompts']:
            seed=task_seed(42,uid,prompt['id'])
            wav=args.output/'wav'/fingerprint(uid)[:24]/(prompt['id']+'.wav')
            signature=fingerprint([settings,uid,prompt,seed])
            if not reusable_wav(wav,signature):
                if args.stage=='evaluate': raise ValueError('Missing/corrupt WAV: '+str(wav))
                if tts is None:
                    from src.methods.tts.qwen_inference import QwenSpeakerInference
                    print('Loading Qwen',flush=True)
                    tts=QwenSpeakerInference(model_name=args.qwen_model,device=args.device)
                    if tts.tts.model.config.speaker_encoder_config.enc_dim!=2048: raise ValueError('Native Qwen interface mismatch')
                print(f'GENERATE {len(records)+1}/{len(selected)*len(metadata["prompts"])} {uid} {prompt["id"]}',flush=True)
                seed_everything(seed)
                temporary=wav.with_name(wav.stem+'.partial.wav')
                started=time.monotonic()
                tts.generate(vector,prompt['text'],temporary,language='Japanese',prototype_path=None,max_new_tokens=args.max_new_tokens)
                if not valid_audio(temporary): raise ValueError('Invalid generated WAV')
                temporary.replace(wav)
                write_json(wav.with_suffix('.json'),{'signature':signature,'wav_sha256':digest(wav),'char_uid':uid,'prompt':prompt,'seed':seed,'speaker_sha256':fingerprint(vector.tolist()),'generation_seconds':time.monotonic()-started})
            x,sr=sf.read(wav)
            records.append({'char_uid':uid,'prompt':prompt,'seed':seed,'wav':str(wav),'signature':signature,
                            'duration_seconds':len(x)/sr,'sample_rate':sr,'peak':float(np.max(np.abs(x))),
                            'clipping_fraction':float(np.mean(np.abs(x)>=.999))})
            write_json(args.output/'audio_manifest.json',records)
            write_json(args.output/'progress.json',{'status':'running','stage':'generate','completed_wavs':len(records),'expected_wavs':len(selected)*len(metadata['prompts'])})
            if args.character: page(args.output,metadata,records)
    del tts;gc.collect()
    if args.device=='cuda': torch.cuda.empty_cache()
    if args.stage=='generate':
        print('Generation complete',flush=True);return
    extractor=None; vectors=default_vectors={uid:[] for uid in selected}
    per_prompt=[]
    for number,r in enumerate(records,1):
        wav=Path(r['wav']);cache=wav.with_suffix('.wavlm.npz')
        signature=fingerprint([r['signature'],digest(wav),'wavlm-sv-first15s-repeat1s-fp16-v1'])
        v=None
        if cache.is_file():
            try:
                with np.load(cache,allow_pickle=False) as data:
                    if str(data['signature'].item())==signature and data['emb'].shape==(512,): v=unit(data['emb'])
            except (ValueError,OSError,KeyError): pass
        if v is None:
            if extractor is None:
                print('Loading WavLM',flush=True);extractor=PortableWavLM(args.device,args.wavlm_model)
            v=extractor.encode(wav)
            tmp=cache.with_name(cache.name+'.tmp.npz');np.savez_compressed(tmp,emb=v,signature=signature);tmp.replace(cache)
        vectors[r['char_uid']].append(v)
        per_prompt.append({'char_uid':r['char_uid'],'prompt_id':r['prompt']['id'],'secs':float(v@references[r['char_uid']]),'wav':r['wav']})
        if number%10==0: print(f'WavLM {number}/{len(records)}',flush=True)
    generated=np.stack([unit(np.mean(vectors[uid],axis=0)) for uid in selected])
    save_archive(args.output/'generated_wavlm_embeddings.npz',selected,generated)
    write_csv(args.output/'per_prompt_results.csv',per_prompt)
    stability={}
    for uid in selected:
        v=np.stack(vectors[uid]);sim=np.clip(v@v.T,-1,1);pairs=sim[np.triu_indices(len(v),1)]
        stability[uid]={'mean_pairwise_cosine':float(pairs.mean()),'min_pairwise_cosine':float(pairs.min()),'prompt_ids':[p['id'] for p in metadata['prompts']],'cosine_matrix':sim.tolist()}
    write_json(args.output/'stability.json',stability)
    if args.character:
        write_json(args.output/'diagnostic_summary.json',{'status':'complete','scope':'single-character diagnostic, not full-test metrics','char_uid':args.character,'mean_prompt_secs':float(np.mean([r['secs'] for r in per_prompt])), 'stability':stability[args.character]})
    else:
        rows,summary=score(keys,generated,np.stack([references[k] for k in keys]),metadata['splits'])
        for row in rows:
            uid=row['char_uid'];row['num_wavs']=len(vectors[uid]);row['mean_prompt_secs']=float(np.mean([r['secs'] for r in per_prompt if r['char_uid']==uid]));row['stability_cosine']=stability[uid]['mean_pairwise_cosine']
        write_csv(args.output/'per_character_results.csv',rows)
        summary.update(status='complete',method=metadata['method'],sample_count=1,secs=summary['cosine_mean'],top1_percent=100*summary['r1'],top5_percent=100*summary['r5'],
                       mean_prompt_secs=float(np.mean([r['secs'] for r in per_prompt])),aggregation='unit mean of five unit prompt embeddings, compared to character WavLM prototype; identical to existing M1 evaluator',
                       best_of_k=None,validation_gate_passed=metadata['validation_gate_passed'],reference_limitation=metadata['reference_limitation'])
        write_json(args.output/'summary.json',summary)
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    write_json(args.output/'progress.json',{'status':'complete','wav_count':len(records),'characters':len(selected)})
    print('COMPLETE '+str(args.output),flush=True)


if __name__=='__main__': main()
