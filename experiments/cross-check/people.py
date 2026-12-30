"""Every photo used on the page, read afresh in the test copy: is any end replaced, does any note appear? people.py CODE. Then two old wrong readings drawn with and without the check."""
import sys, json, shutil, tempfile, cv2, numpy as np; from pathlib import Path
sys.path.insert(0,sys.argv[1]); cv2.setNumThreads(1); import body3d, read_person as rp, prepare_necklace as pn, place_necklace as pl
tmp=Path(tempfile.mkdtemp())
for d in sorted(Path("tryon-data/tests/people").glob("*"))+sorted(Path("tryon-data/people").glob("*")):
    ph=next(iter(d.glob("photo.*")),None)
    if ph is None: ph=next((f for r in ("tryon-data/uploads","tryon-data/test-photos") for f in Path(r).rglob("*") if f.is_file() and __import__("hashlib").sha256(f.read_bytes()).hexdigest()[:12]==d.name),None)
    if ph is None or not (d/"body.npz").exists(): print(d.name[:6],"photo not found"); continue
    o=tmp/d.name; rp.detect(ph,o); shutil.copy(d/"body.npz",o); notes=body3d.add(pn.load(ph),o); j=json.loads((o/"person.json").read_text())
    print(d.name[:6],"apart",j["ends_apart_cm"],j["hide_how"],"iris",j["iris_scale"],"notes",notes+rp.scale_doubt(j),flush=True)
T=[]
for n in ("w5","w7"):
    ph=Path(f"experiments/worn/photos/{n}.jpg"); im=pn.load(ph)[...,:3]; row=[]
    for check in (0,1):
        o=tmp/f"{n}{check}"; shutil.copytree(f"experiments/worn/read/{n}",o); z=np.load(f"experiments/sam3d/results/{n}.npz"); np.savez(o/"body.npz",**{k.replace("plain_",""):z[k] for k in z.files if not k.startswith(("long_","mirror_"))})
        keep=body3d.APART_CM; body3d.APART_CM=keep if check else 99; body3d.add(im,o); body3d.APART_CM=keep
        N=Path("tryon-data/necklaces/pendant-wood"); a=rp.extend(ph,o,o/"area",pl.room(o,N)); pl.wear(a,N,o/"out"); v=cv2.imread(str(o/"out/result.png")); s=min(v.shape[:2]); v=cv2.resize(v[:s,:s],(640,640)); 
        for c,t in (((255,255,255),6),((0,0,0),2)): cv2.putText(v,"with check" if check else "without check",(12,625),0,1,c,t)
        row.append(v)
    T.append(np.hstack(row))
cv2.imwrite("experiments/cross-check/result.jpg",np.vstack(T)); shutil.rmtree(tmp)
