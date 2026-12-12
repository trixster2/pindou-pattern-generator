import sys; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from beadnet.constraints import check,repair,articulation
from beadnet.labelgen import inject_isolated,break_bridge,make_label
import random
def test_isolated_and_repair():
    g=np.full((10,10),-1); g[2:8,2:8]=1; g[0,0]=2
    assert check(g)['isolated']==1
    g2,c=repair(g); assert check(g2)['isolated']==0 and c[0]['operation']=='remove_isolated'
def test_no_fill_notch():
    g=np.full((5,5),1); g[0,2]=-1  # notch, 3 neighbors
    g2,c=repair(g); assert g2[0,2]==-1
def test_fill_enclosed():
    g=np.full((5,5),1); g[2,2]=-1
    g2,c=repair(g); assert g2[2,2]==1
def test_articulation_bridge():
    g=np.full((5,9),-1); g[1:4,1:4]=1; g[2,4]=1; g[1:4,5:8]=1
    assert articulation(g>=0)[2,4]
    g2,log=break_bridge(g,random.Random(0))
    assert check(g2)['components']==2
def test_inject_isolated_guaranteed():
    g=np.full((20,20),-1); g[8:12,8:12]=1
    g2,log=inject_isolated(g,random.Random(0))
    assert check(g2)['isolated']==1
def test_fg_requires_mask():
    try:
        make_label("x.jpg",mode="fg"); assert False
    except ValueError: pass
def test_empty_no_crash():
    g=np.full((10,10),-1); assert check(g)['beads']==0
def test_check_counts_articulation():
    g=np.full((5,9),-1); g[1:4,1:4]=1; g[2,4]=1; g[1:4,5:8]=1
    assert check(g)['articulation_count']>=1
def test_full_color_noise():
    from beadnet.labelgen import inject_color_noise
    g=np.zeros((10,10),int); g2,log=inject_color_noise(g,random.Random(0))
    assert log['changed']>0 and log['colors_after']>1
def test_small_grid_no_crash():
    for n in (1,2):
        g=np.zeros((n,n),int); inject_isolated(g,random.Random(0))
def test_tie_fill_deterministic():
    g=np.array([[1,2,1],[2,-1,2],[1,2,1]])
    results={repair(g)[0][1,1] for _ in range(5)}; assert len(results)==1
if __name__=='__main__':
    for n,f in list(globals().items()):
        if n.startswith('test_'): f(); print('PASS',n)
