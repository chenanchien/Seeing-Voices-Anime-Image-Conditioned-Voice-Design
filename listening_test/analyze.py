"""Listening-test summary: mean 1-5 'fits the image' score per method, overall and by set / seen / gender.
Reads responses/responses/*.json (ArtifactData export) and decodes clip ids with key.json."""
import json, glob, statistics as st, random
key = json.load(open('key.json'))
picks = {p['char_uid']: p for f in ('picks.json', 'picks2.json') for p in json.load(open(f))}
items = {i['id']: i for i in json.load(open('items.json'))}
notes = json.load(open('listener_notes.json'))
rows = []  # (listener, set, char_uid, method, score, seen, gender, familiar)
for f in glob.glob('responses/responses/*.json'):
    d = json.load(open(f)); lid = f.split('/')[-1][:-5]; d = d.get('data', d)
    if d.get('v') != 3 or lid in notes.get('exclude', []): continue
    prof = {**notes.get('profile', {}).get(lid, {}), **(d.get('profile') or {})}
    for iid, r in d['ratings'].items():
        for cid, s in r.items():
            k = key[cid]; p = picks[k['char_uid']]
            rows.append((lid, items[iid]['set'], k['char_uid'], k['method'], s, p['seen'], p['gender'], bool(d.get('familiar', {}).get(iid)), prof))
def ci(x):
    random.seed(0); m = [st.mean(random.choices(x, k=len(x))) for _ in range(2000)]; m.sort()
    return st.mean(x), m[50], m[1949]
def table(name, sel):
    print(f'\n{name}')
    for meth in ('B2', 'M1', 'M2'):
        x = [r[4] for r in rows if r[3] == meth and sel(r)]
        if x: print(f'  {meth}  {ci(x)[0]:.2f}  95% CI [{ci(x)[1]:.2f}, {ci(x)[2]:.2f}]  n={len(x)}')
print('listeners', len({r[0] for r in rows}), '(kiosk', len({r[0] for r in rows if r[0].startswith('kiosk-')}), ') ratings', len(rows), '| excluded', len(notes.get('exclude', [])))
table('all', lambda r: True)
table('set 1', lambda r: r[1] == 1); table('set 2', lambda r: r[1] == 2)
table('seen voice actor', lambda r: r[5]); table('unseen voice actor', lambda r: not r[5])
table('female', lambda r: r[6] == 'female'); table('male', lambda r: r[6] == 'male')
table('excluding listener-sets flagged as heard-real', lambda r: f'{r[0]}:set{r[1]}' not in notes)
table('understands most Japanese', lambda r: r[8].get('ja') == 2)
table('little or no Japanese / not answered', lambda r: r[8].get('ja') != 2)
table('team listeners', lambda r: not r[0].startswith('kiosk-'))
table('poster-session visitors (kiosk)', lambda r: r[0].startswith('kiosk-'))

# matching task (own 35 characters, match.json): accuracy per method (chance 1/3); trials without v=2 predate it
mitems = json.load(open('match.json'))
img_of = {key[i['m'][0]]['char_uid']: i['id'] for i in mitems}
picks.update({p['char_uid']: p for p in json.load(open('picks_match.json'))})
mrows = []
for f in glob.glob('responses/responses/*.json'):
    d = json.load(open(f)); lid = f.split('/')[-1][:-5]; d = d.get('data', d)
    if lid in notes.get('exclude', []): continue
    prof = {**notes.get('profile', {}).get(lid, {}), **(d.get('profile') or {})}
    mt = d.get('match') or {}
    for t in (mt.get('trials', []) if mt.get('v') == 2 else []):
        if t.get('ans'):
            k = key[t['clip']]; mrows.append((k['method'], t['ans'] == img_of[k['char_uid']], picks[k['char_uid']]['gender'], lid.startswith('kiosk-'), prof))
if mrows:
    print('\nmatching accuracy (chance 33%)')
    for meth in ('Real', 'B2', 'M1', 'M2'):
        x = [float(r[1]) for r in mrows if r[0] == meth]
        if x: m, lo, hi = ci(x); print(f'  {meth:4s}  {100*m:.0f}%  95% CI [{100*lo:.0f}, {100*hi:.0f}]  n={len(x)}')
    for who, sel in (('team', False), ('kiosk', True)):
        part = {meth: [float(r[1]) for r in mrows if r[0] == meth and r[3] == sel] for meth in ('Real', 'B2', 'M1', 'M2')}
        if any(part.values()): print(f'  {who}: ' + '  '.join(f'{m} {100*sum(x)/len(x):.0f}% (n={len(x)})' for m, x in part.items() if x))
    for who, sel in (('understands most Japanese', True), ('little or no Japanese / not answered', False)):
        part = {meth: [float(r[1]) for r in mrows if r[0] == meth and (r[4].get('ja') == 2) == sel] for meth in ('Real', 'B2', 'M1', 'M2')}
        if any(part.values()): print(f'  {who}: ' + '  '.join(f'{m} {100*sum(x)/len(x):.0f}% (n={len(x)})' for m, x in part.items() if x))
