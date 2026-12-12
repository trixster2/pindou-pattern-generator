import numpy as np,torch,torch.nn.functional as F,sys,time
sys.path.insert(0,'.')
from model import BeadFormerS
dev='cuda'; print(torch.cuda.get_device_name(0),flush=True)
cache=np.load('cache.npz'); imgs=cache['imgs']
lab=np.load('labels58.npz'); labels,fg=lab['labels'],lab['fg']
sets=np.load('sets.npz'); LAB=np.load('palette_lab.npy')
set_keys=['24','48','72','96','120','221','264','291']
D=np.sqrt(((LAB[:,None]-LAB[None])**2).sum(-1))
SOFT=np.exp(-D/5.0); SOFT/=SOFT.sum(1,keepdims=True)
soft=torch.tensor(SOFT,dtype=torch.float32,device=dev)
rng=np.random.default_rng(0); perm=rng.permutation(len(imgs)); tr,va=perm[:500],perm[500:]
model=BeadFormerS(LAB).to(dev)
print('params',sum(p.numel() for p in model.parameters()),flush=True)
opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0.01)
EPOCHS=400; sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
t0=time.time()
for ep in range(EPOCHS):
    model.train(); tot=0
    for i in range(0,len(tr),16):
        b=tr[i:i+16]; B=len(b)
        sk=set_keys[rng.integers(len(set_keys))]
        avail=np.tile(sets[f'avail_{sk}'],(B,1)).copy()
        # random exclude 0-5 colors
        for j in range(B):
            cand=np.where(avail[j])[0]
            if len(cand)>10:
                ex=rng.choice(cand,size=rng.integers(0,6),replace=False); avail[j,ex]=False
        mapping=sets[f'map_{sk}']
        y=labels[b].copy(); m=y>=0; y[m]=mapping[y[m]]
        x=torch.tensor(imgs[b],dtype=torch.float32,device=dev).permute(0,3,1,2)/255
        yt=torch.tensor(y.astype(np.int64),device=dev)
        ft=torch.tensor(fg[b],dtype=torch.float32,device=dev)
        av=torch.tensor(avail,device=dev)
        mode=torch.ones(B,device=dev)
        mc=torch.zeros(B,dtype=torch.long,device=dev)
        logits,fg_logit,risk=model(x,av,58,mode,mc)
        mask=yt>=0
        hard=F.cross_entropy(logits.permute(0,2,3,1)[mask],yt[mask])
        logp=F.log_softmax(logits,dim=1)
        soft_loss=-(soft[yt.clamp(min=0)]*logp.permute(0,2,3,1)).sum(-1)[mask].mean()
        fg_loss=F.binary_cross_entropy_with_logits(fg_logit,ft)
        loss=hard+0.5*soft_loss+fg_loss
        opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item()
    sched.step()
    if ep%40==0 or ep==EPOCHS-1:
        model.eval()
        with torch.no_grad():
            av=torch.ones(len(va),291,dtype=torch.bool,device=dev)
            x=torch.tensor(imgs[va],dtype=torch.float32,device=dev).permute(0,3,1,2)/255
            logits,fg_logit,_=model(x,av,58,torch.ones(len(va),device=dev),
                                   torch.zeros(len(va),dtype=torch.long,device=dev))
            pred=logits.argmax(1).cpu().numpy(); yv=labels[va]; mm=yv>=0
            acc=(pred[mm]==yv[mm]).mean(); dE=D[pred[mm],yv[mm]].mean()
            colors=np.mean([len(set(pred[j][mm[j]].tolist())) for j in range(len(va))])
            fgp=fg_logit.cpu().numpy()>0; iou=(fgp&fg[va]).sum()/(fgp|fg[va]).sum()
        print(f'ep{ep} t{time.time()-t0:.0f}s loss{tot:.1f} acc{acc:.3f} dE{dE:.2f} colors{colors:.1f} fgIoU{iou:.3f}',flush=True)
        torch.save(model.state_dict(),'beadformer_s.pt')
print('saved beadformer_s.pt')
