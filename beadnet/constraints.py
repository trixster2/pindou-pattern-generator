import numpy as np
from collections import deque
REPAIR_VERSION='repair-0.2'
def _neigh(fg):
    p=np.pad(fg,1)
    return p[:-2,1:-1].astype(int)+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]
def components(fg):
    H,W=fg.shape; ids=np.full((H,W),-1,int); sizes=[]
    for y in range(H):
        for x in range(W):
            if fg[y,x] and ids[y,x]<0:
                cid=len(sizes); q=deque([(y,x)]); ids[y,x]=cid; n=0
                while q:
                    cy,cx=q.popleft(); n+=1
                    for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]:
                        ny,nx=cy+dy,cx+dx
                        if 0<=ny<H and 0<=nx<W and fg[ny,nx] and ids[ny,nx]<0:
                            ids[ny,nx]=cid; q.append((ny,nx))
                sizes.append(n)
    return ids,sizes
def articulation(fg):
    """Tarjan articulation points on 4-neighbor grid graph, recursive DFS."""
    H,W=fg.shape; disc=np.full((H,W),-1,int); low=np.zeros((H,W),int)
    out=np.zeros_like(fg); timer=[0]
    import sys as _s; _s.setrecursionlimit(100000)
    def dfs(y,x,py,px):
        disc[y,x]=low[y,x]=timer[0]; timer[0]+=1; children=0
        for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]:
            ny,nx=y+dy,x+dx
            if not(0<=ny<H and 0<=nx<W and fg[ny,nx]): continue
            if disc[ny,nx]<0:
                children+=1; dfs(ny,nx,y,x)
                low[y,x]=min(low[y,x],low[ny,nx])
                if py>=0 and low[ny,nx]>=disc[y,x]: out[y,x]=True
            elif (ny,nx)!=(py,px):
                low[y,x]=min(low[y,x],disc[ny,nx])
        if py<0 and children>1: out[y,x]=True
    for y in range(H):
        for x in range(W):
            if fg[y,x] and disc[y,x]<0: dfs(y,x,-1,-1)
    return out
def check(grid,per_cell=False):
    fg=grid>=0; neigh=_neigh(fg)
    isolated=fg&(neigh==0); endpoint=fg&(neigh==1)
    ids,sizes=components(fg)
    art=articulation(fg)
    colors=len(set(grid[fg].tolist())) if fg.any() else 0
    r=dict(beads=int(fg.sum()),colors=colors,isolated=int(isolated.sum()),
           endpoint_count=int(endpoint.sum()),articulation_count=int(art.sum()),
           components=len(sizes),comp_sizes=sorted(sizes,reverse=True)[:10],
           risk_score=round(int(isolated.sum())*3+int(art.sum())*1.0+max(0,len(sizes)-1)*2,2))
    if per_cell:
        risk=np.zeros(grid.shape,int)
        risk[endpoint]=1; risk[art]=2; risk[isolated]=3
        r['risk_map']=risk.tolist(); r['isolated_mask']=isolated.tolist()
        r['endpoint_mask']=endpoint.tolist(); r['articulation_mask']=art.tolist()
        r['component_ids']=ids.tolist()
    return r
def repair(grid):
    g=grid.copy(); changes=[]
    for _ in range(3):
        fg=g>=0; neigh=_neigh(fg); acted=False
        for y,x in zip(*np.where(fg&(neigh==0))):
            changes.append(dict(operation='remove_isolated',position=[int(y),int(x)],
                                old_color=int(g[y,x]),new_color=-1))
            g[y,x]=-1; acted=True
        fg=g>=0; neigh=_neigh(fg)
        for y,x in zip(*np.where((~fg)&(neigh==4))):  # strict enclosed hole only
            vals=[g[y+dy,x+dx] for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]]
            new=int(sorted(set(vals),key=lambda v:(-vals.count(v),v))[0])  # tie: smallest index
            changes.append(dict(operation='fill_enclosed_hole',position=[int(y),int(x)],
                                old_color=-1,new_color=new))
            g[y,x]=new; acted=True
        if not acted: break
    return g,changes
