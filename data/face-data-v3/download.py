import os, json, urllib.request, urllib.parse, time, io, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

OUT = os.path.expanduser('~/workspace/beadformer-weights/face-data-v3')
IMG = os.path.join(OUT, 'images512'); os.makedirs(IMG, exist_ok=True)
OLD = os.path.expanduser('~/workspace/beadformer-weights/real-data-v3/manifest.json')
TARGET = 1200
# new queries (diverse real people) + deeper pages of old portrait queries
QUERIES = [
 'smiling woman portrait','smiling man portrait','young woman smiling','young man smiling',
 'asian woman portrait','asian man portrait','african woman portrait','african man portrait',
 'elderly woman portrait','elderly man portrait','woman headshot','man headshot',
 'businesswoman portrait','businessman portrait','woman beard glasses portrait',
 'man beard portrait','woman glasses smiling','man glasses smiling',
 'woman curly hair portrait','woman long hair portrait','woman short hair portrait',
 'man suit portrait','woman dress smiling','couple smiling portrait',
 'friends group portrait smiling','woman hat smiling','man hat portrait',
 'woman traditional dress portrait','street portrait woman','street portrait man',
 'close up face woman','close up face man','woman face smiling outdoor',
 'man face smiling outdoor','senior couple portrait','mother daughter portrait',
 'father son portrait','woman laughing portrait','man laughing portrait',
 'woman portrait studio','man portrait studio','person smiling camera',
 'woman red hair portrait','woman blonde portrait','man bald portrait',
 'woman freckles portrait','indian woman portrait','indian man portrait',
 'latina woman portrait','woman hijab portrait','man turban portrait',
]
OLD_QUERIES = ['woman portrait','man portrait','girl portrait face','boy portrait face',
 'elderly portrait','woman smiling outdoor','man smiling outdoor','person portrait photography',
 'woman hat portrait','man glasses portrait','woman dress portrait','couple portrait',
 'person standing portrait']
H = {'User-Agent': 'Mozilla/5.0 bead-research (open-license dataset)'}

def fetch(url, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=timeout).read()

seen = set()
if os.path.exists(OLD):
    for r in json.load(open(OLD)):
        seen.add(r['openverse_id'])
    print('exclude existing ids', len(seen), flush=True)
man_path = os.path.join(OUT, 'manifest.json')
existing = []
if os.path.exists(man_path):
    existing = json.load(open(man_path))
    for r in existing:
        seen.add(r['openverse_id'])
    print('resume existing', len(existing), flush=True)

cands = []
def collect(q, pages):
    for page in pages:
        if len(existing) + len(cands) >= TARGET * 1.7:
            return
        p = urllib.parse.urlencode({'q': q, 'license': 'cc0,by,by-sa', 'page_size': 20,
            'page': page, 'mature': 'false', 'filter_dead': 'true', 'categories': 'photograph'})
        for attempt in range(3):
            try:
                d = json.loads(fetch(f'https://api.openverse.org/v1/images/?{p}'))
                break
            except Exception as e:
                print('api err', q, page, e, flush=True); time.sleep(3 + attempt * 3)
        else:
            continue
        if not d.get('results'):
            break
        for r in d['results']:
            if r['id'] in seen:
                continue
            w, h = r.get('width') or 0, r.get('height') or 0
            if w < 400 or h < 400:
                continue
            if max(w, h) / max(1, min(w, h)) > 2.2:
                continue
            seen.add(r['id'])
            cands.append((q, r))
        time.sleep(0.35)

for q in QUERIES:
    collect(q, range(1, 4))
    print('q', q, 'cands', len(cands), flush=True)
    if len(existing) + len(cands) >= TARGET * 1.7:
        break
if len(existing) + len(cands) < TARGET * 1.5:
    for q in OLD_QUERIES:
        collect(q, range(4, 10))  # deeper pages, ids deduped vs old 2000
        print('old-q', q, 'cands', len(cands), flush=True)
        if len(existing) + len(cands) >= TARGET * 1.7:
            break
# round-robin shuffle-ish: interleave by query order already grouped; stride reorder for diversity
cands = cands[::3] + cands[1::3] + cands[2::3]
print('candidates total', len(cands), flush=True)
json.dump([{'query': q, 'id': r['id']} for q, r in cands],
          open(os.path.join(OUT, 'candidates.json'), 'w'))

def dl(item):
    q, r = item
    fn = f"face_{r['id'][:12]}.jpg"; path = os.path.join(IMG, fn)
    if os.path.exists(path) and os.path.getsize(path) > 8000:
        try:
            im = Image.open(path); im.verify()
            if Image.open(path).size == (512, 512):
                return (q, r, fn)
        except Exception:
            pass
    for url in [r.get('thumbnail'), r.get('url')]:
        if not url:
            continue
        try:
            blob = fetch(url, timeout=40)
            if len(blob) < 8000:
                continue
            im = Image.open(io.BytesIO(blob)).convert('RGB')
            if min(im.size) < 300:
                continue
            w, h = im.size; s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
            im = im.resize((512, 512), Image.LANCZOS)
            im.save(path, quality=90)
            return (q, r, fn)
        except Exception:
            continue
    return None

manifest = list(existing)
have_ids = {r['openverse_id'] for r in manifest}
need = TARGET - len(manifest)
pool = cands[:max(need * 2, need + 200)]
print('downloading pool', len(pool), 'need', need, flush=True)
done = 0
with ThreadPoolExecutor(max_workers=10) as ex:
    futs = {ex.submit(dl, it): it for it in pool}
    for f in as_completed(futs):
        res = f.result(); done += 1
        if res and len(manifest) < TARGET:
            q, r, fn = res
            if r['id'] not in have_ids:
                have_ids.add(r['id'])
                manifest.append({'category': 'face', 'file': fn, 'query': q,
                    'openverse_id': r['id'], 'title': r.get('title'),
                    'creator': r.get('creator'), 'license': r.get('license'),
                    'license_version': r.get('license_version'),
                    'license_url': r.get('license_url'), 'source': r.get('source'),
                    'foreign_landing_url': r.get('foreign_landing_url'), 'url': r.get('url'),
                    'attribution': r.get('attribution'), 'width': r.get('width'),
                    'height': r.get('height'), 'downloaded_size': [512, 512]})
        if done % 200 == 0:
            print('progress', done, '/', len(pool), 'kept', len(manifest), flush=True)
            json.dump(manifest, open(man_path, 'w'), indent=1, ensure_ascii=False)
# prune files not in manifest (overshoot from parallel pool)
keep = {r['file'] for r in manifest}
for fn in os.listdir(IMG):
    if fn not in keep:
        os.remove(os.path.join(IMG, fn))
json.dump(manifest, open(man_path, 'w'), indent=1, ensure_ascii=False)
from collections import Counter
print('FINAL', len(manifest), Counter(r['license'] for r in manifest),
      Counter(r['source'] for r in manifest), flush=True)
