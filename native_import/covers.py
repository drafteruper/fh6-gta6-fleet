"""Remove only matched, independently indexed compartment covers."""
import numpy as np
from fit import require

def groups(faces,n):
    roots=np.arange(n)
    for _ in range(100):
        old=roots.copy()
        np.minimum.at(roots,faces,np.broadcast_to(roots[faces].min(1)[:,None],faces.shape))
        roots=roots[roots]
        if np.array_equal(old,roots):break
    require(np.all(roots[faces]==roots[faces[:,0],None]),'component convergence')
    return roots[faces[:,0]]

def uncover(model,pos,idx):
    ids=groups(idx,len(pos))
    sel=np.zeros(len(idx),bool)
    for k,count in zip(*np.unique(ids,return_counts=True)):
        if count not in (2,4,8,18,22,24,40,228):continue
        mask=ids==k
        t=pos[idx[mask]]
        x,y,z=t.min((0,1));X,Y,Z=t.max((0,1))
        if x>-350 or X<350:continue
        if model=='gr86':
            
            if -2010<y<-1700 and -1800<Y<-1495 and z>155 and Z<500:sel|=mask
        elif model=='gtr_r35' and count in (4,8) and 910<y<1460 and 1600<Y<1890 and z>140 and Z<300:sel|=mask
    expected={'gr86':138,'gtr_r35':12}
    require(sel.sum()==expected[model],f'{model} unknown cover layout: {sel.sum()}')
    return idx[~sel]
