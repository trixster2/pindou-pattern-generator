import os,json,urllib.request,urllib.parse,time
from PIL import Image
OUT=os.path.expanduser('~/workspace/beadformer-weights/real-eval-images')
manifest=json.load(open(os.path.join(OUT,'manifest.json')))
headers={'User-Agent':'Mozilla/5.0 bead-eval research'}
seen={m['url'] for m in manifest if m['category']!='landscape'}
def fetch(q,page=1):
    p=urllib.parse.urlencode({'q':q,'license':'cc0,by,by-sa','page_size':20,'mature':'false','source':'flickr,wikimedia','page':page})
    return json.load(urllib.request.urlopen(urllib.request.Request('https://api.openverse.org/v1/images/?'+p,headers=headers),timeout=30))['results']
def download(r,fn,cat,q):
    path=os.path.join(OUT,fn)
    blob=urllib.request.urlopen(urllib.request.Request(r.get('thumbnail') or r['url'],headers=headers),timeout=30).read()
    if len(blob)<8000: raise ValueError('small')
    open(path,'wb').write(blob); im=Image.open(path); im.verify(); im=Image.open(path)
    if min(im.size)<300: raise ValueError('dims')
    return {'category':cat,'file':fn,'query':q,'title':r.get('title'),'creator':r.get('creator'),'license':r.get('license'),
      'license_version':r.get('license_version'),'license_url':r.get('license_url'),'source':r.get('source'),
      'foreign_landing_url':r.get('foreign_landing_url'),'url':r.get('url'),'attribution':r.get('attribution'),
      'width':r.get('width'),'height':r.get('height'),'downloaded_size':list(im.size)}
new=[m for m in manifest if m['category']!='landscape' and m['file']!='portrait_02.jpg']
# landscape replacements
got=0
for queries_index,q in enumerate(['mountain lake nature','alpine lake mountains','ocean beach coast','forest trees nature','desert dunes landscape']):
    for r in fetch(q):
        if got>=min(8,(queries_index+1)*2): break
        if r['url'] in seen or (r.get('width') or 0)<500 or (r.get('height') or 0)<400: continue
        try:
            m=download(r,f'landscape_{got:02d}.jpg','landscape',q)
        except Exception as e:
            print('skip',r.get('title'),e); continue
        seen.add(r['url']); new.append(m); got+=1; print('landscape',got,m['license'],m['title'])
    time.sleep(0.5)
# portrait_02 replacement
for r in fetch('man portrait face smiling'):
    if r['url'] in seen: continue
    try:
        m=download(r,'portrait_02.jpg','portrait','man portrait face smiling')
    except Exception as e: continue
    new.append(m); print('portrait replacement',m['license'],m['title']); break
new.sort(key=lambda m:(m['category'],m['file']))
json.dump(new,open(os.path.join(OUT,'manifest.json'),'w'),indent=1,ensure_ascii=False)
print('total',len(new))
from collections import Counter; print(Counter(m['category'] for m in new)); print(Counter(m['license'] for m in new))
