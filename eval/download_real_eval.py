import os, json, urllib.request, urllib.parse, time
OUT=os.path.expanduser('~/workspace/beadformer-weights/real-eval-images')
os.makedirs(OUT, exist_ok=True)
queries={
 'portrait':['woman portrait face','man portrait face'],
 'landscape':['mountain landscape lake','beach sunset landscape'],
 'pet':['dog pet','cat pet'],
 'food':['food dish plate','fruit food'],
 'real_photo':['street photography city','architecture building street'],
}
headers={'User-Agent':'Mozilla/5.0 bead-eval research'}
manifest=[]
seen=set()
for cat,qs in queries.items():
    got=0
    for q in qs:
        if got>=8: break
        params=urllib.parse.urlencode({'q':q,'license':'cc0,by,by-sa','page_size':20,'mature':'false','filter_dead':'true'})
        url=f'https://api.openverse.org/v1/images/?{params}'
        req=urllib.request.Request(url,headers=headers)
        data=json.load(urllib.request.urlopen(req,timeout=30))
        for r in data['results']:
            if got>=8: break
            if r['id'] in seen: continue
            w,h=r.get('width') or 0,r.get('height') or 0
            if w<400 or h<400: continue
            # use openverse thumbnail (600px) to avoid huge originals
            dl=r.get('thumbnail') or r['url']
            fn=f"{cat}_{got:02d}.jpg"; path=os.path.join(OUT,fn)
            try:
                req2=urllib.request.Request(dl,headers=headers)
                blob=urllib.request.urlopen(req2,timeout=30).read()
                if len(blob)<8000: continue
                open(path,'wb').write(blob)
                # validate image
                from PIL import Image
                im=Image.open(path); im.verify()
                im=Image.open(path)
                if min(im.size)<300: os.remove(path); continue
            except Exception as e:
                print('skip',cat,r.get('title'),e); continue
            seen.add(r['id']); got+=1
            manifest.append({'category':cat,'file':fn,'query':q,'title':r.get('title'),'creator':r.get('creator'),
              'license':r.get('license'),'license_version':r.get('license_version'),'license_url':r.get('license_url'),
              'source':r.get('source'),'foreign_landing_url':r.get('foreign_landing_url'),'url':r.get('url'),
              'attribution':r.get('attribution'),'width':w,'height':h,'downloaded_size':list(im.size)})
            print(cat,got,fn,r.get('license'),r.get('title'))
        time.sleep(0.5)
    print(cat,'total',got)
json.dump(manifest,open(os.path.join(OUT,'manifest.json'),'w'),indent=1,ensure_ascii=False)
print('manifest',len(manifest))
