"""Add readable browsing artifacts without renaming evaluation cache files."""
import csv
import hashlib
import html
import json
import re
import shutil
from pathlib import Path


def build(output, metadata, copy_named=False):
    output=Path(output)
    if not (output/'wav').is_dir():
        raise ValueError('Select the results directory containing wav/')
    rows=[]; cards=[]; hashes=set()
    for uid, info in metadata['splits'].items():
        key=hashlib.sha256(json.dumps(uid,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:24]
        if key in hashes: raise ValueError('Duplicate directory hash')
        hashes.add(key)
        character=metadata['characters'].get(uid,{})
        name=character.get('name') or info.get('name_ja') or uid
        sources=character.get('source_urls') or []
        sources=[s for s in sources if isinstance(s,str) and s.startswith(('https://','http://'))]
        label=re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', f'{uid}__{name}').strip('. ')[:150]+'__'+key[:8]
        audios=[]; count=0
        for prompt in metadata['prompts']:
            pid=prompt['id']
            if not re.fullmatch(r'[A-Za-z0-9_-]+',pid): raise ValueError('Invalid prompt ID')
            wav=output/'wav'/key/(pid+'.wav')
            exists=wav.is_file()
            if exists:
                side=wav.with_suffix('.json')
                if side.exists():
                    saved=json.loads(side.read_text(encoding='utf-8'))
                    if saved.get('char_uid')!=uid: raise ValueError('Sidecar identity mismatch')
                count+=1
                audios.append(f'<p>{html.escape(pid)}：{html.escape(prompt["text"])}</p><audio controls preload="none" src="wav/{key}/{pid}.wav"></audio>')
                if copy_named:
                    dest=output/'named_audio'/label/(label+'__'+pid+'.wav')
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(wav,dest)
            rows.append({'folder_hash':key,'char_uid':uid,'game':info['game'],'character_name':name,'prompt_id':pid,'text':prompt['text'],'wav_relative_path':f'wav/{key}/{pid}.wav','exists':exists,'character_url':sources[0] if sources else ''})
        link=f'<a href="{html.escape(sources[0],quote=True)}" target="_blank" rel="noopener">查看角色外觀／資料</a>' if sources else ''
        cards.append(f'<section><h2>{html.escape(name)}</h2><p>{html.escape(uid)} · {key} · {count}/{len(metadata["prompts"])} 段</p>{link}'+(''.join(audios) if audios else '<p>目前沒有音檔</p>')+'</section>')
    with (output/'character_audio_index.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    page='''<!doctype html><meta charset="utf-8"><title>角色音檔索引</title><style>body{font:18px system-ui;max-width:1000px;margin:32px auto;padding:20px}section{background:#f3f5fa;margin:20px 0;padding:20px;border-radius:12px}audio{width:100%}input{font:inherit;width:95%;padding:12px}</style><h1>角色音檔索引</h1><p>輸入角色名、遊戲名、角色 ID 或資料夾雜湊搜尋。角色資料連結可查看外觀，但不代表頁面上每張圖片都曾用於模型輸入。請保留本頁與 wav 資料夾的相對位置；Google Drive 預覽不一定能播放，請整包下載解壓後開啟。</p><input id="q" placeholder="例如 FAL、girlsfrontline、黍、0e729"><main>'''+''.join(cards)+'''</main><script>document.getElementById('q').addEventListener('input',e=>{let q=e.target.value.toLowerCase();document.querySelectorAll('section').forEach(s=>s.hidden=!s.textContent.toLowerCase().includes(q))})</script>'''
    (output/'characters.html').write_text(page,encoding='utf-8')
    print('Created:',output/'characters.html',output/'character_audio_index.csv')
    print('Characters:',len(hashes),'Existing WAVs:',sum(r['exists'] for r in rows))
    return rows


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--copy-named',action='store_true')
    a=p.parse_args()
    build(a.output,json.loads(a.metadata.read_text(encoding='utf-8')),a.copy_named)
