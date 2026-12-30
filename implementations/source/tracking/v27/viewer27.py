from links import *


def main():
    d = read("fixture")
    old = json.load(gzip.open("baseline/predictions.json.gz"))
    output = []
    priors=read('priors')
    radii={(r['clip'],int(r['i'])-2,r['n']):round(float(r['r90']),1) for r in csv.DictReader(open('results/observations.csv'))}
    def landmarks(u,i,c):
        H=priors[u][i]['H']
        if H is None:return []
        pts=np.array([[x,y] for x in [19,75] for y in [17,33]]+[[47,25],[5.25,25],[88.75,25]])
        img=np.c_[pts-c,np.ones(len(pts))]@np.linalg.inv(H).T
        return [[round(float(x/z),2),round(float(y/z),2)] for x,y,z in img if abs(z)>1e-7 and 0<x/z<640 and 0<y/z<360]
    clocks = {
        (r["clip"], int(r["i"])): r["clock"]
        for r in csv.DictReader(open("results/clocks.csv"))
    }
    for u in sorted(d["data"]):
        if not Path("runs/" + u + ".gz").exists():
            continue
        models = json.load(gzip.open("runs/" + u + ".gz"))[0]
        a=models["v27"]
        cam=np.load("measurements/"+u+".npy")
        z=np.load("measurements/"+u+".npz")
        ix=z["ix"];px=z["px"];mask=np.unpackbits(z['mask'],axis=1).reshape(-1,48,24)
        physical=json.load(gzip.open("measurements/"+u+".gz"))['events']
        def outlines(i):
            out=[]
            for j in np.where(ix[:,0]==i)[0]:
                _,_,x,y,x1,y1,*_=ix[j]
                left=[];right=[]
                for t in range(0,48,3):
                    k=np.flatnonzero(mask[j,t])
                    if len(k):
                        left.append([round(x+k[0]*(x1-x)/24),round(y+t*(y1-y)/48)])
                        right.append([round(x+k[-1]*(x1-x)/24),round(y+t*(y1-y)/48)])
                if left:out.append([left+right[::-1],px[j].round(1).tolist()])
            return out
        b = json.load(gzip.open("runs/" + u + ".gz"))[0]["v18"]
        frames = []

        def ps(seq, i):
            return {n: [round(x, 2), round(y, 2), k] for n, k, x, y in seq[i]["p"]}

        for i, r in enumerate(a):
            l = d["data"][u]["labels"][i + 2] if i < 98 else None
            frames.append(
                dict(
                    ref=l["true"] if l else {},
                    ball=l["ball"] if l else None,
                    estimate=r["b"],
                    src=r["source"],
                    vis=r["visibility"],
                    clock=clocks.get((u, i)),
                    landmarks=landmarks(u,i,r["camera"]),r90={n:radii.get((u,i,n)) for n in r["risk"]},BCF=ps(models["BCF"],i),v22=ps(models["v22"],i),v23=ps(models["v23"],i),v24=ps(models["v24"],i),v25=ps(models["v25"],i),v26=ps(models["v26"],i),v27=ps(a,i),v21=ps(models["v21"],i),prob=r["swapProb"],oldalt={n:next((h for h,z in models["v21"][i]["source"].items() if h!=n and h[0]==n[0] and z=="swap"),"") for n,y in models["v21"][i]["source"].items() if y=="swap"},prev=models["v21"][i]["source"],v20=ps(models["v20"],i),alt=r["alternative"],phase=r["phase"],v19=ps(models['v19'],i),mask=outlines(i),camera=r["camera"],risk=r['risk'],events=[e[0] for e in physical if abs(e[1]-(100+200*i))<=100],
                    v18=ps(b, i),
                    **{k: ps(old[k][u], i) for k in ["v14", "v15", "v16", "v17"]},
                )
            )
        output.append(
            dict(
                clip=u,
                frames=frames,
                spans=[s for s in d["spans"] if s["clip"] == u and s["hz"] == 5],
            )
        )
    Path("review.html").write_text(
        Path("viewer.html")
        .read_text()
        .replace("PAYLOAD", json.dumps(output, separators=(",", ":")))
    )


if __name__ == "__main__":
    main()
