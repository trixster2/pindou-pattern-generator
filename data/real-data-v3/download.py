import os, json, urllib.request, urllib.parse, time, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
OUT=os.path.expanduser('~/workspace/beadformer-weights/real-data-v3')
IMG=os.path.join(OUT,'images'); os.makedirs(IMG,exist_ok=True)
TARGET={'portrait':400,'pet':400,'food':300,'landscape':300,'street':300,'anime_goods':300}
QUERIES={
 'portrait':['woman portrait','man portrait','girl portrait face','boy portrait face','elderly portrait','child portrait smiling','woman smiling outdoor','man smiling outdoor','person portrait photography','woman hat portrait','man glasses portrait','woman dress portrait','couple portrait','person standing portrait'],
 'pet':['dog pet','cat pet','puppy dog','kitten cat','dog portrait','cat portrait','rabbit pet','parrot bird pet','hamster pet','dog running grass','cat sitting window','golden retriever dog','tabby cat','small dog'],
 'food':['food dish plate','fruit food','cake dessert','burger food','sushi food','pizza food','salad bowl food','coffee cup cafe','bread bakery','vegetables market','noodles bowl','ice cream dessert','strawberry fruit','breakfast plate'],
 'landscape':['mountain landscape lake','beach sunset','forest landscape','waterfall nature','desert landscape','snow mountain','river valley landscape','island ocean landscape','autumn forest','green hills landscape','lake reflection mountains','coast cliffs sea','meadow flowers landscape','canyon landscape'],
 'street':['street photography city','architecture building street','city skyline buildings','old town street','market street people','train station architecture','bridge city','cafe street exterior','night city street lights','village street houses','modern building architecture','harbor boats town','shopping street','temple architecture'],
 'anime_goods':['anime figure','anime figurine','cosplay anime','manga figure','anime merchandise','figurine toy collection','anime cosplayer','toy figure photography','plush toy','doll figure','action figure toy','anime convention cosplay','kawaii plush','collectible figure'],
}
H={'User-Agent':'Mozilla/5.0 bead-research (open-license dataset)'}
def fetch(url,timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url,headers=H),timeout=timeout).read()
# collect candidates
cands={c:[] for c in TARGET}; seen=set()
# resume manifest if exists
man_path=os.path.join(OUT,'manifest.json')
existing=[]
if os.path.exists(man_path):
    existing=json.load(open(man_path))
    for r in existing: seen.add(r['openverse_id'])
    print('existing',len(existing),flush=True)
for cat,qs in QUERIES.items():
    have=sum(1 for r in existing if r['category']==cat)
    for q in qs:
        if have+len(cands[cat])>=TARGET[cat]*1.6: break
        for page in range(1,4):
            if have+len(cands[cat])>=TARGET[cat]*1.6: break
            p=urllib.parse.urlencode({'q':q,'license':'cc0,by,by-sa','page_size':20,'page':page,'mature':'false','filter_dead':'true','categories':'photograph'})
            try:
                d=json.loads(fetch(f'https://api.openverse.org/v1/images/?{p}'))
            except Exception as e:
                print('api err',cat,q,page,e,flush=True); time.sleep(2); continue
            if not d.get('results'): break
            for r in d['results']:
                if r['id'] in seen: continue
                w,h=r.get('width') or 0,r.get('height') or 0
                if w<400 or h<400: continue
                if max(w,h)/max(1,min(w,h))>2.2: continue
                seen.add(r['id'])
                cands[cat].append((q,r))
            time.sleep(0.3)
    print(cat,'candidates',len(cands[cat]),'have',have,flush=True)

def dl(item):
    cat,q,r=item
    dl_url=r.get('thumbnail') or r['url']
    fn=f"{cat}_{r['id'][:12]}.jpg"; path=os.path.join(IMG,fn)
    if os.path.exists(path) and os.path.getsize(path)>8000:
        try:
            im=Image.open(path); im.verify(); im=Image.open(path)
            if min(im.size)>=300:
                return (cat,q,r,fn,list(im.size))
        except Exception: pass
    try:
        blob=fetch(dl_url,timeout=40)
        if len(blob)<8000: return None
        open(path,'wb').write(blob)
        im=Image.open(path); im.verify(); im=Image.open(path).convert('RGB')
        if min(im.size)<300: os.remove(path); return None
        im.save(path,quality=90)
        return (cat,q,r,fn,list(im.size))
    except Exception:
        return None

manifest=list(existing)
counts={c:sum(1 for r in manifest if r['category']==c) for c in TARGET}
items=[]
for cat in TARGET:
    need=TARGET[cat]-counts[cat]
    items += [(cat,q,r) for q,r in cands[cat][:need*2]]
print('downloading pool',len(items),'counts',counts,flush=True)
done=0
with ThreadPoolExecutor(max_workers=12) as ex:
    futs={ex.submit(dl,it):it for it in items}
    for f in as_completed(futs):
        res=f.result(); done+=1
        if res:
            cat,q,r,fn,size=res
            if counts[cat]<TARGET[cat]:
                counts[cat]+=1
                manifest.append({'category':cat,'file':fn,'query':q,'openverse_id':r['id'],'title':r.get('title'),
                  'creator':r.get('creator'),'license':r.get('license'),'license_version':r.get('license_version'),
                  'license_url':r.get('license_url'),'source':r.get('source'),
                  'foreign_landing_url':r.get('foreign_landing_url'),'url':r.get('url'),
                  'attribution':r.get('attribution'),'width':r.get('width'),'height':r.get('height'),
                  'downloaded_size':size})
        if done%200==0:
            print('progress',done,'/',len(items),counts,flush=True)
            json.dump(manifest,open(man_path,'w'),indent=1,ensure_ascii=False)
json.dump(manifest,open(man_path,'w'),indent=1,ensure_ascii=False)
print('FINAL',len(manifest),counts)
