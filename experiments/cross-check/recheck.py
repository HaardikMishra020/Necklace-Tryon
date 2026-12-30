"""Real chains (3 new, 5 older people with older wrong and today's readings) with the check, through the full add(). recheck.py CODE"""
import sys,json,shutil,tempfile,hashlib,numpy as np; from pathlib import Path
sys.path.insert(0,sys.argv[1]); import body3d,read_person as rp,prepare_necklace as pn
src=Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")])
NEW={"elegant*":((158,545),(402,538)),"images (2)*":((163,315),(298,283)),"images (5)*":((84,228),(206,250))}; T={}
def one(group,name,ph,o,r,u):
    im=pn.load(ph); at0=np.array(json.loads((o/"person.json").read_text())["crop_at"]); p=json.loads((o/"person.json").read_text()); e=lambda q:np.array([np.linalg.norm(np.array(q[s],float)+q["crop_at"]-r[k])/u for k,s in enumerate(("hide_left","hide_right"))])
    was=e(p); body3d.add(im,o); j=(o/"person.json").read_text(); body3d.add(im,o); assert j==(o/"person.json").read_text(),"differs the second time"; j=json.loads(j); now=e(j); T.setdefault(group,[]).append((was,now)); print(f"{group:8}{name:14} {was.round(1)} -> {now.round(1)} apart {j['ends_apart_cm']} {j['hide_how']}",flush=True)
for pat,r in NEW.items():
    ph=next(Path("tryon-data/test-photos/new-people").glob(pat)); o=Path(tempfile.mkdtemp()); rp.detect(ph,o); shutil.copy(f"tryon-data/test-photos/new-people-3d/{hashlib.sha256(ph.read_bytes()).hexdigest()[:12]}.npz",o/"body.npz"); one("new",ph.stem[:12],ph,o,np.array(r,float),json.loads((o/"person.json").read_text())["px_per_cm"]); shutil.rmtree(o)
for n,real in REAL.items():
    ref=json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); r=np.array([real[0],real[-1]],float)*ref["crop_px"]/800+ref["crop_at"]; z=np.load(f"experiments/sam3d/results/{n}.npz")
    for g,d in (("older 1",f"experiments/worn/read-old/{n}"),("older 2",f"experiments/worn/read/{n}"),("today",f"experiments/corner/read/{n}")):
        if not (Path(d)/"layers.npz").exists(): print(g,n,"no saved layers"); continue
        o=Path(tempfile.mkdtemp())/"x"; shutil.copytree(d,o); np.savez(o/"body.npz",**{k.replace("plain_",""):z[k] for k in z.files if not k.startswith(("long_","mirror_"))}); one(g,n,Path(f"experiments/worn/photos/{n}.jpg"),o,r,ref["px_per_cm"]); shutil.rmtree(o.parent)
for g,v in T.items(): v=np.array(v); print(f"{g}: average {v[:,0].mean():.2f} -> {v[:,1].mean():.2f}, worst {v[:,0].max():.1f} -> {v[:,1].max():.1f}")
