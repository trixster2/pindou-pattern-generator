import torch, torch.nn as nn, torch.nn.functional as F
class BeadFormerS(nn.Module):
    def __init__(self,lab,d=192):
        super().__init__()
        self.color_emb=nn.Embedding(291,d)
        with torch.no_grad():
            self.color_emb.weight[:,:3]=torch.tensor(lab,dtype=torch.float32)/50.0
        self.cond=nn.Sequential(nn.Linear(291+4,d),nn.GELU(),nn.Linear(d,d))
        self.stem=nn.Sequential(nn.Conv2d(3,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv2d(64,128,3,stride=2,padding=1),nn.GroupNorm(8,128),nn.GELU(),
            nn.Conv2d(128,d,3,stride=2,padding=1),nn.GroupNorm(8,d),nn.GELU())
        layer=nn.TransformerEncoderLayer(d,6,d*4,batch_first=True,activation='gelu')
        self.tr=nn.TransformerEncoder(layer,4)
        self.pos=nn.Parameter(torch.randn(1,87*87,d)*0.02)
        self.color_head=nn.Linear(d,291); self.fg_head=nn.Linear(d,1); self.risk_head=nn.Linear(d,3)
    def forward(self,x,avail,grid,mode,max_colors):
        B=x.shape[0]
        feat=self.stem(x)  # B,d,32,32
        feat=F.interpolate(feat,size=(grid,grid),mode='bilinear',align_corners=False)
        tok=feat.flatten(2).transpose(1,2)+self.pos[:,:grid*grid]
        cond_in=torch.cat([avail.float(),mode.float().reshape(B,1),
            (max_colors.float()/291).reshape(B,1),
            torch.full((B,1),grid/87,device=x.device),
            (max_colors>0).float().reshape(B,1)],dim=1)
        tok=tok+self.cond(cond_in).unsqueeze(1)
        tok=self.tr(tok)
        logits=self.color_head(tok).reshape(B,grid,grid,291).permute(0,3,1,2)
        logits=logits.masked_fill(~avail.bool().reshape(B,291,1,1),-1e4)
        fg=self.fg_head(tok).reshape(B,grid,grid)
        risk=self.risk_head(tok).reshape(B,grid,grid,3).permute(0,3,1,2)
        return logits,fg,risk
