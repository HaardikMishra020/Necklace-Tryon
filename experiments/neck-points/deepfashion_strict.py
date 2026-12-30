"""The strict count: an end only counts where the chain leaves the neck. Also: does a longer chain leave the neck lower and wider?"""
import io,json,zipfile,re,random,collections,cv2,numpy as np; from pathlib import Path; from PIL import Image
H=Path("tryon-data/deepfashion"); cv2.setNumThreads(1); ok=json.loads((H/"ok.json").read_text()); z=zipfile.ZipFile(H/"parsing.zip"); K={}; out=collections.Counter()
for k,v in ok.items():
    e=v["ends"]; u=v["ppc"]
    if "3_back" in k or "2_side" in k: out["back or side view"]+=1; continue
    m=np.array(Image.open(io.BytesIO(z.read(f"segm/{k}.png")))); n=(m==20).astype(np.uint8); top=min(x["y"] for x in e); low=top+max(x["drop"] for x in e)*u; runs=[]
    for f in (.25,.4,.55): r=n[int(top+f*(low-top))]; runs.append(int((np.diff(np.r_[0,r])==1).sum()))
    if np.median(runs)>2: out["several chains at once"]+=1; continue
    good=[]
    for i,x in enumerate(e):
        R=int(2*u); p=m[max(0,x["y"]-R):x["y"]+R,max(0,x["x"]-R):x["x"]+R]; good.append(x["why"] not in("bare skin","face") and x["y"]-top<4*u and -2<x["below"]<11 and (p==15).mean()>.08)
    if e[1]["x"]-e[0]["x"]<4*u: good=[False,False]
    if not any(good): out["no end at the neck"]+=1; continue
    K[k]=dict(v,good=good,drop=float((low-top)/u),wide=(e[1]["x"]-e[0]["x"])/u,below=float(np.mean([x["below"] for x in e])))
print("strict:",len(K),"photos |",sum(all(v["good"]) for v in K.values()),"with both ends |",sum(sum(v["good"]) for v in K.values()),"ends |",len({re.search(r"id_\d+",k)[0] for k in K}),"outfits | left out:",dict(out)); print("hidden by",collections.Counter(x["why"] for v in K.values() for x,g in zip(v["ends"],v["good"]) if g))
B=[v for v in K.values() if all(v["good"])]; d,w,b=(np.array([v[q] for v in B]) for q in("drop","wide","below"))
for lo,hi,n in((0,4,"choker, under 4"),(4,8,"short, 4-8"),(8,14,"medium, 8-14"),(14,24,"long, 14-24"),(24,99,"very long")): s=(d>=lo)&(d<hi); print(f"{n:18}{s.sum():5} photos | ends {np.median(b[s]):.1f} cm below the chin, middle half {np.percentile(b[s],25):.1f}-{np.percentile(b[s],75):.1f} | {np.median(w[s]):.1f} cm apart, {np.percentile(w[s],25):.1f}-{np.percentile(w[s],75):.1f}")
skin=np.array([all(x["why"]=="edge" for x in v["ends"]) for v in B])
for n,s in(("under 4",d<4),("4-8",(d>=4)&(d<8)),("8 and more",d>=8)): s=s&skin; print("nothing covers the ends, drop",n,":",s.sum(),"photos |",f"{np.median(b[s]):.1f} cm below the chin, {np.median(w[s]):.1f} cm apart" if s.any() else "")
(H/"strict.json").write_text(json.dumps(K,default=lambda o:o.item())); C=np.zeros((256,3),np.uint8); C[:]=(170,140,110); C[0]=(255,255,255); C[14]=(150,190,240); C[15]=(120,165,225); C[13]=(40,50,70); C[20]=(0,0,230); T=[]
for k in random.Random(8).sample(sorted(K),24):
    v=K[k]; m=np.array(Image.open(io.BytesIO(z.read(f"segm/{k}.png")))); e=v["ends"]; u=v["ppc"]; s=300/(30*u); t=min(x["y"] for x in e)-15*u; M=np.float32([[s,0,150-np.mean([x["x"] for x in e])*s],[0,s,-t*s]]); q=cv2.warpAffine(C[m],M,(300,330),flags=cv2.INTER_NEAREST,borderValue=(200,200,200))
    for x,g in zip(e,v["good"]):
        if g: cv2.circle(q,(int(x["x"]*s+M[0,2]),int(x["y"]*s+M[1,2])),7,(0,190,0),2)
    cv2.putText(q,"drop %.0f cm"%v["drop"],(5,16),0,.45,(0,0,0),1); T.append(q)
cv2.imwrite(str(H/"strict.jpg"),np.vstack([np.hstack(T[i:i+8]) for i in range(0,24,8)]))
