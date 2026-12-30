"""Iris scale against eye distance, and 3D neck corners against the photo search, on every photo. Only measures."""
import json, sys, re, cv2, numpy as np; from pathlib import Path
sys.path.insert(0,"tryon"); sys.dont_write_bytecode=True; cv2.setNumThreads(1)
import read_person as rp
src=Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")])
NECK=(3343,1596); out={}
def find(n):
    for r in ("tryon-data/test-photos/people","experiments/worn/photos","tryon-data/worn-photos"):
        for p in Path(r).glob("*"):
            if p.stem==n: return p
    g=list(Path(f"tryon-data/tests/people/{n}").glob("photo.*")); return g[0] if g else None
for n in ["p%d"%i for i in range(1,8)]+["w%d"%i for i in range(1,11)]:
    ph=find(n); f=Path(f"experiments/sam3d/results/{n}.npz")
    if not ph or not f.exists(): print(n,"missing",ph); continue
    im=rp.load(ph); W=im.shape[1]
    try: face,yaw,eyes=rp.find_face(im)
    except SystemExit as e: print(n,e); continue
    ppc=3.46*eyes/22
    d=[max(np.linalg.norm(face[a,:2]-face[b,:2]) for a,b in ((c+1,c+3),(c+2,c+4))) for c in rp.IRIS]     # widest across, each eye
    z=np.load(f); b={k[6:]:z[k] for k in z.files if k.startswith("plain_")}; w,h=z["size"]
    q=b["pred_vertices"][list(NECK)]+b["pred_cam_t"]; c3=(q[:,:2]/q[:,2:]*b["focal"]+(w/2,h/2))*W/w
    s3=float(b["focal"]/q[:,2].mean()*W/w/100)
    out[n]=dict(ppc=ppc,yaw=yaw,iris_px=[float(v) for v in d],iris=float(np.mean(d))/1.17/ppc,body=s3/ppc,c3=c3.tolist())
    print(n,"yaw %.0f"%yaw,"iris px",np.round(d,1),"| scale against eye distance: iris %.2f  3D body %.2f"%(out[n]["iris"],out[n]["body"]),flush=True)
json.dump(out,open("experiments/cross-check/measured.json","w"),indent=1)
v=np.array([[o["iris"],o["body"]] for o in out.values()]); print("middle",np.median(v,0).round(2),"spread",v.std(0).round(3))
P,Q,A=[],[],[]
for n,real in REAL.items():
    if n not in out: continue
    old=json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); new=json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()); u=old["px_per_cm"]
    r=np.array([real[0],real[-1]],float)*old["crop_px"]/800+old["crop_at"]; c2=np.array([new["hide_left"],new["hide_right"]],float)+new["crop_at"]; c3=np.array(out[n]["c3"])
    for k in (0,1):
        a,b=(c2[k]-r[k])/u,(c3[k]-r[k])/u; P.append(a);Q.append(b);print(n,"LR"[k],"photo",a.round(1),"3D",b.round(1),"apart %.1f"%np.linalg.norm(a-b),new["hide_how"][k])
P,Q=np.array(P),np.array(Q); N=np.linalg.norm
for w in (0,.25,.33,.5,.67,1): e=N(P*(1-w)+Q*w,axis=1); print("share of 3D %.2f: average %.2f worst %.1f"%(w,e.mean(),e.max()))
far=N(P-Q,axis=1)
for t in (1,1.3,1.6): print("apart over",t,":",(far>t).sum(),"ends, photo error there %.2f, elsewhere %.2f"%(N(P,axis=1)[far>t].mean() if (far>t).any() else 0,N(P,axis=1)[far<=t].mean()))
