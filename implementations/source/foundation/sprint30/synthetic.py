from lens import *
def inputs():
    # independent development fixture with known projective map
    rng=np.random.default_rng(17)
    ims=[];test=[];xyz=[]
    for i in range(120):
        x=rng.uniform([52,2],[89,48],(10,2))
        H=np.array([[rng.uniform(7.8,10),rng.uniform(-.6,.6),240],[rng.uniform(-.3,.3),rng.uniform(3.1,4.2),140],[rng.uniform(-.002,.002),rng.uniform(.001,.004),1.]])
        k=rng.uniform(-.05,.03)
        def draw(u):
            y=np.c_[u-[70,25],np.ones(len(u))]@H.T
            return distort(y[:,:2]/y[:,2:],k)
        im=np.zeros((288,480),np.uint8)
        a=np.array([[47,0],[94,0],[94,50],[47,50]])
        cv.polylines(im,[draw(np.linspace(a,np.roll(a,1,0),50,axis=1).reshape(-1,2)).round().astype('i')],True,255,2)
        test.append(draw(x));xyz.append(x)
        ims.append(borders(im))
    h=solve(np.stack(ims))
    err=np.linalg.norm(project(h[None],np.stack(test)[None])[0]-xyz,axis=-1)
    print('geometry',np.percentile(err,[50,90,95,99]),h[:,9].mean())
    assert np.median(err)<.65
if __name__=='__main__':inputs()
