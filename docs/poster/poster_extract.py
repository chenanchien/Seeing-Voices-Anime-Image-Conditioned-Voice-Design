"""Per-utterance poster data (run from the repo root with .venv/bin/python): F0, SECS, WavLM
embedding for every generated test utterance, plus each test character's reference prototype,
reference F0 and gender. Reuses the cached features, so nothing is re-embedded."""
import csv
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, ".")
from src.common.io import ROOT
from src.dataset import load_clips, load_embeddings
from src.evaluate import Features, characters

OUT = sys.argv[1]
rows, info = characters()
test = [r for r in rows if r["part"] == "test"]
spk = load_embeddings("wavlm-sv", ROOT)
P = np.stack([np.mean([spk[k] for k in r["reference_ids"]], 0) for r in test]).astype(np.float32)
P /= np.linalg.norm(P, axis=1, keepdims=True)
idx = {r["char_uid"]: i for i, r in enumerate(test)}

clips = {x["clip_uid"]: x for r in test for x in load_clips([info[r["char_uid"]]], ROOT, rate=16)}
feats = Features(asr=False)
ref_f0 = []
for r in test:
    f = [feats.get([clips[k]["audio_path"]])[clips[k]["audio_path"]]["f0"] for k in r["reference_ids"]]
    f = [x for x in f if x]
    ref_f0.append(float(np.median(f)) if f else np.nan)

outs = list(csv.DictReader(open("data/baselines/baseline_outputs.csv"))) + \
    list(csv.DictReader(open("data/eval/m1_m2_outputs.csv")))
outs = [o for o in outs if o["char_uid"] in idx]
F = feats.get([o["path"] for o in outs])
meth, prompt, ci, f0, E = [], [], [], [], []
for o in outs:
    r = F[o["path"]]
    meth.append(o["method"])
    prompt.append(o["path"].rsplit("/", 1)[1][:3] if o["method"] in ("M1", "M2") else "b")
    ci.append(idx[o["char_uid"]])
    f0.append(r["f0"] or np.nan)
    E.append(np.asarray(r["emb1"], np.float32))
E = np.stack(E)
ci = np.array(ci)
secs = (E * P[ci]).sum(1)

# dataset overview: characters per game and gender over the whole split (train/val/test)
games = Counter((info[r["char_uid"]]["game"], info[r["char_uid"]]["gender"], r["part"]) for r in rows)
np.savez(OUT, method=np.array(meth), prompt=np.array(prompt), char=ci, f0=np.array(f0), emb=E, secs=secs,
         proto=P, ref_f0=np.array(ref_f0), uid=np.array([r["char_uid"] for r in test]),
         gender=np.array([info[r["char_uid"]]["gender"] for r in test]),
         seen=np.array([info[r["char_uid"]]["actor_seen"] for r in test]))
json.dump([[g, s, p, n] for (g, s, p), n in games.items()], open(OUT.replace(".npz", "_games.json"), "w"))
print(Counter(meth), len(test))
