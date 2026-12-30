"""How many DeepFashion-MultiModal outlines (labels only, no photos) could teach neck points? deepfashion_count.py PART PARTS, then without arguments for the summary."""
import sys,io,json,zipfile,re,collections,cv2,numpy as np; from pathlib import Path; from PIL import Image
H=Path("tryon-data/deepfashion"); cv2.setNumThreads(1); FACE,SKIN,HAIR,NECK,CLOTHES=14,15,13,20,(1,2,4,21,9,23)
def look(m):
    n=m==NECK
    if n.sum()<15: return None
    f=m==FACE; r=dict(px=int(n.sum())); ys,xs=np.where(n); h,w=m.shape
    if f.sum()<200: return {**r,"face":0}
    fy,fx=np.where(f); U=(np.percentile(fy,99.5)-np.percentile(fy,.5))/17.0; chin=np.percentile(fy,99.5); r.update(face=1,ppc=float(U),side=float((fx.max()-fx.min())/(fy.max()-fy.min())),edge=bool(ys.max()>=h-3 or xs.min()<3 or xs.max()>=w-3))
    k=max(3,int(U*1.2))|1; c,l,s,_=cv2.connectedComponentsWithStats(cv2.dilate(n.astype(np.uint8),np.ones((k,k),np.uint8))); big=1+np.argmax([(n&(l==i)).sum() for i in range(1,c)]); ys,xs=np.where(n&(l==big)); r["share"]=len(ys)/r["px"]
    mid=xs[ys>=np.percentile(ys,92)].mean(); ends=[]; low=ys.max()
    for a in (xs<mid,xs>mid):
        if a.sum()<4: ends.append(None); continue
        i=np.argmin(ys[a]); x,y=xs[a][i],ys[a][i]
        R=max(3,int(.8*U)); p=m[max(0,y-R):y+R+1,max(0,x-R):x+R+1]; around={"hair":(p==HAIR).mean(),"clothes":np.isin(p,CLOTHES).mean(),"edge":(p==0).mean(),"face":(p==FACE).mean()}; why=max(around,key=around.get); ends.append(dict(x=int(x),y=int(y),why=why if around[why]>.06 else "bare skin",below=float((y-chin)/U),drop=float((low-y)/U)))
    r["ends"]=ends; return r
if len(sys.argv)>1:
    z=zipfile.ZipFile(H/"parsing.zip"); L=[n for n in z.namelist() if n.endswith(".png")][int(sys.argv[1])::int(sys.argv[2])]; out={}
    for n in L:
        v=look(np.array(Image.open(io.BytesIO(z.read(n)))))
        if v: out[Path(n).stem]=v
    (H/f"part{sys.argv[1]}.json").write_text(json.dumps([len(L),out]))
else:
    P=[json.loads(p.read_text()) for p in sorted(H.glob("part*.json"))]; A={k:v for p in P for k,v in p[1].items()}; print(sum(p[0] for p in P),"outlines read;",len(A),"with a necklace")
    F={k:v for k,v in A.items() if v["face"]}; print("face visible too:",len(F)); ok={}
    for k,v in F.items():
        e=v["ends"]; good=[x and x["why"] not in("bare skin","face") for x in e]
        if not v["edge"] and all(e) and any(good) and max(x["drop"] for x in e)>1 and v["share"]>.6: ok[k]=(v,good)
    both=[k for k,(v,g) in ok.items() if all(g)]; ids=lambda K:len({re.search(r"id_\d+",k)[0] for k in K}); print("whole chain in the picture and at least one good end:",len(ok),"| both ends:",len(both),"| different outfits:",ids(ok))
    d=np.array([max(x["drop"] for x in v["ends"]) for v,_ in ok.values()]); u=np.array([v["ppc"] for v,_ in ok.values()]); print("drop cm 10/50/90%:",np.percentile(d,[10,50,90]).round(1),"| under 6:",(d<6).sum(),"6-12:",((d>=6)&(d<12)).sum(),"12-20:",((d>=12)&(d<20)).sum(),"over 20:",(d>=20).sum()); print("pixels per cm 10/50/90%:",np.percentile(u,[10,50,90]).round(1))
    print("hidden by",collections.Counter(x["why"] for v,_ in ok.values() for x in v["ends"])); print("view",collections.Counter(re.search(r"_(\d_\w+?)_segm",k)[1] for k in ok)); print("men",sum(k.startswith("MEN") for k in ok))
    b=np.array([np.mean([x["below"] for x in ok[k][0]["ends"]]) for k in both]); e=np.array([np.mean([x["drop"] for x in ok[k][0]["ends"]]) for k in both])
    for lo,hi in((0,6),(6,12),(12,20),(20,99)): s=(e>=lo)&(e<hi); print(f"drop {lo}-{hi} cm: {s.sum()} photos, ends below the chin {np.median(b[s]):.1f} cm" if s.any() else "")
    (H/"ok.json").write_text(json.dumps({k:v for k,(v,_) in ok.items()}))
