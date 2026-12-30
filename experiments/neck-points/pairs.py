"""Photos of one person wearing a short AND a long chain: for each side, both ends if both can be seen. Outlines only."""
import io,json,re,zipfile,cv2,numpy as np; from PIL import Image; from concurrent.futures import ThreadPoolExecutor; from pathlib import Path
cv2.setNumThreads(1); q=zipfile.ZipFile("tryon-data/deepfashion/parsing.zip"); N=[n for n in q.namelist() if n.endswith("_segm.png") and "3_back" not in n and "2_side" not in n]
def two(job):
    n,data=job; m=np.array(Image.open(io.BytesIO(data))); a=m==20
    if a.sum()<60: return
    fy,fx=np.where(m==14)
    if len(fy)<200 or fy.min()<3 or fx.min()<3 or fx.max()>=m.shape[1]-3: return
    chin=np.percentile(fy,99.5); u=(chin-np.percentile(fy,.5))/17; c,l,st,_=cv2.connectedComponentsWithStats(a.astype(np.uint8),connectivity=8); C=[]
    for i in range(1,c):
        if st[i][4]<30: continue
        ys,xs=np.where(l==i); low=ys.max(); mid=xs[ys>=np.percentile(ys,92)].mean(); E=[]
        for s in(xs<mid,xs>mid):
            if s.sum()<4: E.append(None); continue
            j=np.argmin(ys[s]); x,y=int(xs[s][j]),int(ys[s][j]); R=int(1.2*u); p=m[max(0,y-R):y+R+1,max(0,x-R):x+R+1]; near={"hair":(p==13).mean(),"clothes":np.isin(p,(1,2,4,21,9,23)).mean(),"edge":(p==0).mean()}; w=max(near,key=near.get); E.append([x,y,w] if near[w]>.06 and (p==15).mean()>.05 and -2<(y-chin)/u<11 else None)
        tops=[e[1] for e in E if e]
        if tops and xs.max()-xs.min()>4*u: C.append([float((low-min(tops))/u),E])
    C.sort(key=lambda t:t[0])
    if len(C)<2: return
    a,b=C[0],C[-1]
    if a[0]>4 or b[0]<6: return
    ok=[bool(x and y and y[1]-x[1]<6*u and abs(x[0]-y[0])<4*u) for x,y in zip(a[1],b[1])]
    if any(ok): return dict(id=Path(n).stem[:-5],short=a,long=b,ok=ok,px_per_cm=float(u),lower=[float((y[1]-x[1])/u) for x,y,o in zip(a[1],b[1],ok) if o])
with ThreadPoolExecutor(2) as pool: T=[t for i in range(0,len(N),500) for t in pool.map(two,[(n,q.read(n)) for n in N[i:i+500]]) if t]
Path("tryon-data/deepfashion/pairs.json").write_text(json.dumps(T)); w=set(json.load(open("tryon-data/deepfashion/wanted.json"))); lo=np.concatenate([t["lower"] for t in T]); print(len(T),"photos with a choker and a longer chain,",sum(sum(t["ok"]) for t in T),"sides,",len({re.search(r"id_\d+",t["id"])[0] for t in T}),"outfits | not downloaded yet:",sum(t["id"] not in w for t in T),f"| long one lower by {np.median(lo):.1f} cm, middle half {np.percentile(lo,25):.1f}-{np.percentile(lo,75):.1f}")
