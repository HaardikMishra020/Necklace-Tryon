"""The finished check on readings that were wrong before, and on today's: check.py CODE"""
import sys, json, copy, numpy as np; from pathlib import Path
sys.path.insert(0,sys.argv[1]); import body3d, read_person as rp, prepare_necklace as pn
src=Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")])
E={}
for n,real in REAL.items():
    z=np.load(f"experiments/sam3d/results/{n}.npz"); b={k.replace("plain_",""):z[k] for k in z.files if not k.startswith(("long_","mirror_"))}
    W=pn.load(Path(f"experiments/worn/photos/{n}.jpg")).shape[1]; ref=json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); r=np.array([real[0],real[-1]],float)*ref["crop_px"]/800+ref["crop_at"]
    for name,f in (("before",f"experiments/worn/read-old/{n}/person.json"),("later",f"experiments/worn/read/{n}/person.json"),("today",f"experiments/corner/read/{n}/person.json")):
        if not Path(f).exists(): continue
        p=json.loads(Path(f).read_text()); err=lambda q:[float(np.linalg.norm(np.array(q[s])+q["crop_at"]-r[k])/ref["px_per_cm"]) for k,s in enumerate(("hide_left","hide_right"))]
        was=err(p); body3d.check_ends(p,b,W); now=err(p); once=copy.deepcopy(p); body3d.check_ends(p,b,W); assert p==once,"not the same the second time"
        E.setdefault(name,[]).append((was,now)); print(n,name,"apart",p["ends_apart_cm"],"error",np.round(was,1),"->",np.round(now,1),p["hide_how"])
for k,v in E.items(): v=np.array(v); print(k,"average %.2f -> %.2f, worst %.1f -> %.1f"%(v[:,0].mean(),v[:,1].mean(),v[:,0].max(),v[:,1].max()))
f=json.loads(Path("experiments/cross-check/measured.json").read_text())
for s in (None,.8,1.0,1.3): print("iris",s,rp.scale_doubt({"iris_scale":s}))
