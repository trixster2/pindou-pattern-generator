import numpy as np
from collections import deque
def check(grid):
    """grid: HxW int, -1=empty, else color idx. Returns manufacturing report."""
    H,W=grid.shape; fg=grid>=0
    # isolated: fg cell with no 4-neighbor fg
    pad=np.pad(fg,1)
    neigh=pad[:-2,1:-1].astype(int)+pad[2:,1:-1]+pad[1:-1,:-2]+pad[1:-1,2:]
    isolated=int((fg&(neigh==0)).sum())
    narrow=int((fg&(neigh==1)).sum())  # single-connection cells (risk level2)
    # connected components 4-neighbor
    seen=np.zeros_like(fg); comps=[]
    for y in range(H):
        for x in range(W):
            if fg[y,x] and not seen[y,x]:
                q=deque([(y,x)]); seen[y,x]=True; size=0
                while q:
                    cy,cx=q.popleft(); size+=1
                    for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]:
                        ny,nx=cy+dy,cx+dx
                        if 0<=ny<H and 0<=nx<W and fg[ny,nx] and not seen[ny,nx]:
                            seen[ny,nx]=True; q.append((ny,nx))
                comps.append(size)
    colors=len(set(grid[fg].tolist())) if fg.any() else 0
    return dict(beads=int(fg.sum()),colors=colors,isolated=isolated,
                narrow_conn=narrow,components=len(comps),
                comp_sizes=sorted(comps,reverse=True)[:10],
                risk_score=round(isolated*3+narrow*0.5+max(0,len(comps)-1)*2,2))
def repair(grid):
    """Remove isolated cells, fill single-cell holes. Returns (grid, changes)."""
    g=grid.copy(); changes=0
    H,W=g.shape
    for _ in range(3):
        fg=g>=0; pad=np.pad(fg,1)
        neigh=pad[:-2,1:-1].astype(int)+pad[2:,1:-1]+pad[1:-1,:-2]+pad[1:-1,2:]
        iso=fg&(neigh==0)
        if iso.any(): g[iso]=-1; changes+=int(iso.sum())
        # fill holes: empty cell with >=3 fg neighbors -> majority color
        holes=(~fg)&(neigh>=3)
        ys,xs=np.where(holes)
        for y,x in zip(ys,xs):
            vals=[g[y+dy,x+dx] for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]
                  if 0<=y+dy<H and 0<=x+dx<W and g[y+dy,x+dx]>=0]
            if vals: g[y,x]=max(set(vals),key=vals.count); changes+=1
        if not iso.any() and len(ys)==0: break
    return g,changes
if __name__=='__main__':
    g=np.full((10,10),-1); g[2:8,2:8]=1; g[0,0]=2; g[5,5]=-1
    print('before',check(g))
    g2,c=repair(g); print('after',check(g2),'changes',c)
