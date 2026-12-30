"""The user's idea: with more length the ends spread until the shoulder holds them, then only the drop grows. Test 1: many people. Test 2: one person wearing a short and a long chain."""
import sys,io,json,zipfile,re,cv2,numpy as np; from pathlib import Path; from PIL import Image; from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1); z=zipfile.ZipFile(sys.argv[1]); P=[v for v in json.loads(z.read("points.json"))["photos"] if v["left"] and v["right"]]; rng=np.random.default_rng(0)
d=np.array([v["drop_cm"] for v in P]); w=np.array([(v["right"][0]-v["left"][0])/v["px_per_cm"] for v in P]); b=np.array([((v["left"][1]+v["right"][1])/2-v["face"][3])/v["px_per_cm"] for v in P])
boot=lambda x:np.percentile([np.median(rng.choice(x,len(x))) for _ in range(1000)],[2.5,97.5]); print("TEST 1, many people")
for lo,hi in((1,2),(2,3),(3,4),(4,5),(5,6),(6,8),(8,10),(10,13),(13,18),(18,25),(25,60)):
    s=(d>=lo)&(d<hi); a=boot(w[s]); print(f"  drop {lo:2}-{hi:2} cm: {np.median(w[s]):4.1f} cm apart (sure within {a[0]:.1f}-{a[1]:.1f}) | {np.median(b[s]):.1f} below the chin | {s.sum()} photos")
def fit(d,w): # rises in a line, then flat; least absolute error
    best=min(((np.abs(w-(f-g*np.clip(k-d,0,None))).mean(),k,f,g) for k in np.arange(3,20,.5) for f in np.arange(9,11.5,.1) for g in np.arange(0,2,.1)),key=lambda t:t[0]); return best
e,k,f,g=fit(d,w); K=[fit(d[i],w[i])[1] for i in (rng.integers(0,len(d),len(d)) for _ in range(12))]; print(f"  rises {g:.1f} cm per cm of drop, stops at a drop of {k:.1f} cm (repeats {min(K):.1f}-{max(K):.1f}), then stays {f:.1f} cm apart"); s=d>=k; print("  after that: r between drop and distance %.2f"%np.corrcoef(np.argsort(np.argsort(d[s])),np.argsort(np.argsort(w[s])))[0,1])
q=zipfile.ZipFile("tryon-data/deepfashion/parsing.zip"); N=[n for n in q.namelist() if n.endswith("_segm.png") and "3_back" not in n and "2_side" not in n]
def two(job):
    n,data=job; m=np.array(Image.open(io.BytesIO(data))); a=m==20
    if a.sum()<60: return
    fy,fx=np.where(m==14)
    if len(fy)<200 or fy.min()<3: return
    chin=np.percentile(fy,99.5); u=(chin-np.percentile(fy,.5))/17; c,l,st,_=cv2.connectedComponentsWithStats(a.astype(np.uint8),connectivity=8); C=[]
    for i in range(1,c):
        if st[i][4]<30: continue
        ys,xs=np.where(l==i); low=ys.max(); mid=xs[ys>=np.percentile(ys,92)].mean(); E=[]
        for s in(xs<mid,xs>mid):
            if s.sum()<4: break
            j=np.argmin(ys[s]); x,y=xs[s][j],ys[s][j]; R=int(1.2*u); p=m[max(0,y-R):y+R+1,max(0,x-R):x+R+1]; E.append((x,y,max((p==13).mean(),(p==0).mean())>.06 and (p==15).mean()>.05))
        if len(E)==2 and all(e[2] for e in E) and abs(E[0][1]-E[1][1])<3*u and E[1][0]-E[0][0]>4*u: C.append(((low-min(E[0][1],E[1][1]))/u,(E[1][0]-E[0][0])/u,((E[0][1]+E[1][1])/2-chin)/u))
    C.sort()
    if len(C)>1 and C[-1][0]-C[0][0]>2: return C[0]+C[-1]+(n,)
with ThreadPoolExecutor(2) as pool: T=[t for i in range(0,len(N),500) for t in pool.map(two,[(n,q.read(n)) for n in N[i:i+500]]) if t]
A=np.array([t[:6] for t in T]); Path("tryon-data/deepfashion/two.json").write_text(json.dumps([t[6] for t in T])); print("\nTEST 2, same person, short and long chain together:",len(A),"photos")
for name,s in(("short one is a choker (drop under 4)",A[:,0]<4),("short one already hangs 4 cm or more",A[:,0]>=4)):
    x=A[s]
    if len(x)<5: print("  ",name,len(x)); continue
    dw,dh=x[:,4]-x[:,1],x[:,5]-x[:,2]; print(f"  {name}: {len(x)} | drop {np.median(x[:,0]):.0f} -> {np.median(x[:,3]):.0f} cm | long chain's ends wider by {np.median(dw):.1f} cm (sure within {boot(dw)[0]:.1f} to {boot(dw)[1]:.1f}), lower by {np.median(dh):.1f} cm ({boot(dh)[0]:.1f} to {boot(dh)[1]:.1f}); lower in {100*(dh>0).mean():.0f}% of them")
