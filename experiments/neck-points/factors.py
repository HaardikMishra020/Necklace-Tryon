"""Which measurable things go with where the chain leaves the neck? Outlines only, photos with both ends. factors.py PACK"""
import sys,io,json,zipfile,re,cv2,numpy as np; from PIL import Image; cv2.setNumThreads(1)
z=zipfile.ZipFile(sys.argv[1]); R=[]; N=[]
for v in json.loads(z.read("points.json"))["photos"]:
    if not(v["left"] and v["right"]): continue
    m=np.array(Image.open(io.BytesIO(z.read(f"maps/{v['id']}.png")))); u=v["px_per_cm"]; l,r=np.array(v["left"],float),np.array(v["right"],float); n=m==20; f=m==14; fy,fx=np.where(f); chin=np.percentile(fy,99.5)
    ys,xs=np.where(n); t=cv2.distanceTransform(n.astype(np.uint8),cv2.DIST_L2,5); top=min(l[1],r[1]); upper=n.copy(); upper[int(top+.6*v["drop_cm"]*u):]=0; chain=2*np.median(t[upper&(t>=np.median(t[n]))])/u if upper.any() else np.nan
    lowband=ys>top+.8*v["drop_cm"]*u; pend=(xs[lowband].max()-xs[lowband].min())/u if lowband.any() else np.nan
    # width of the bare neck half way between chin and ends
    row=int(np.clip((chin+min(l[1],r[1]))/2,0,m.shape[0]-1)); s=np.where(m[row]==15)[0]; neck=(s.max()-s.min())/u if len(s) else np.nan
    midf=np.median(fx[fy>chin-.25*(chin-fy.min())]); turn=abs((midf-(np.percentile(fx,2)+np.percentile(fx,98))/2)/u); facew=(np.percentile(fx,99)-np.percentile(fx,1))/u
    box=m[int(top):int(top+6*u)]; cloth=np.isin(box,(1,2,4,21,9,23)).sum(); skin=(box==15).sum(); col=skin/max(1,skin+cloth)
    R.append((v["drop_cm"],chain,pend,neck,turn,facew,col,abs(l[1]-r[1])/u,sum(h=="hair" for h in v["hidden_by"]),(r[0]-l[0])/u,((l[1]+r[1])/2-chin)/u)); N.append(re.search(r"id_\d+",v["id"])[0])
A=np.array(R,float); A=A[np.isfinite(A).all(1)]; names=["drop of the chain","thickness of the chain","width of the lowest part","neck width seen","head turn","face width seen","bare skin (neckline)","one end higher","ends under hair"]; print(len(A),"photos with both ends")
rk=lambda x:np.argsort(np.argsort(x)).astype(float); X=np.c_[[rk(A[:,i]) for i in range(9)]].T; X=(X-X.mean(0))/X.std(0); rng=np.random.default_rng(0)
for t,name in((9,"DISTANCE between the ends"),(10,"HEIGHT below the chin")):
    y=rk(A[:,t]); y=(y-y.mean())/y.std(); w=np.linalg.lstsq(X,y,rcond=None)[0]; r2=1-((y-X@w)**2).mean(); fold=rng.integers(0,5,len(y)); base=np.zeros(len(y)); 
    def cv(cols):
        p=np.zeros(len(y))
        for k in range(5): q=np.linalg.lstsq(X[fold!=k][:,cols],y[fold!=k],rcond=None)[0]; p[fold==k]=X[fold==k][:,cols]@q
        return 1-((y-p)**2).mean()
    allc=list(range(9)); full=cv(allc); print(f"\n{name}: middle {np.median(A[:,t]):.1f} cm, middle half {np.percentile(A[:,t],25):.1f}-{np.percentile(A[:,t],75):.1f}; all together explain {100*full:.0f}% of the differences")
    for i in sorted(allc,key=lambda i:-abs(w[i])):
        a=np.argsort(A[:,i],kind="stable"); q=len(a)//4; print(f"  {names[i]:26} alone r={np.corrcoef(X[:,i],y)[0,1]:+.2f} | together {w[i]:+.2f} | lost without it {100*(full-cv([c for c in allc if c!=i])):.1f}% | lowest quarter {np.median(A[a[:q],t]):.1f} cm, highest {np.median(A[a[-q:],t]):.1f} cm")
for lo,hi in((0,4),(4,8),(8,99)):
    s=(A[:,0]>=lo)&(A[:,0]<hi); a=A[s]; thin=a[:,1]<=np.median(a[:,1]); print(f"drop {lo}-{hi} cm: thin chain {np.median(a[thin,1])*10:.0f} mm: {np.median(a[thin,9]):.1f} apart, {np.median(a[thin,10]):.1f} below | thick {np.median(a[~thin,1])*10:.0f} mm: {np.median(a[~thin,9]):.1f} apart, {np.median(a[~thin,10]):.1f} below ({s.sum()})")
