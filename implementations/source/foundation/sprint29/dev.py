from model import *
from visual import solve,white,cv
def observation(i):
    q=np.isin(np.unique(np.r_[0:401:2,-50:0:10,0:401:5]),ts)
    p=np.load(D/f'p{i}.npz')
    with (D/f'f{i}').open('rb') as fp:
        a=[]
        for ok in q:
            d=fp.read(int.from_bytes(fp.read(4),'little'))
            if ok:a.append(white(cv.imdecode(np.frombuffer(d,np.uint8),1)))
    return p['a'][q],p['v'][q],np.c_[solve(np.stack(a)),np.zeros(201)]
if __name__=='__main__':
    batch=list(range(20))
    a,v,f=map(np.stack,zip(*(observation(i) for i in batch)))
    pred,m,h=infer(a,v,f,loadnets(False),['live','integrated','hybrid','A','AB','ABC','ABCDE','ABCDEF','ABCEF','ABCF'])
    y=np.load(D/'O.npy',mmap_mode='r')[batch][:,50:][:,grid,:10]
    for k,p in pred.items():
        e=norm(p-y)
        print(k,(e<=5).mean(),np.sqrt((e**2).mean()),m[k])
