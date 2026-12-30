"""The neck-end cross-check on new photos, one at a time; the app is not changed.
Put photos in tryon-data/test-photos/new-people, start Kaggle, then: python experiments/cross-check/new_photos.py [PHOTO ...]
Each photo gets a picture in experiments/cross-check/new: the ends found (green = photo, orange = 3D body), the app as it is, and with the check."""
import sys, json, shutil, subprocess, tempfile, hashlib, time, os
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","1"); ROOT=Path(__file__).resolve().parents[2]; os.chdir(ROOT)
work=Path(tempfile.mkdtemp()); code=work/"code"; code.mkdir()
for f in [*Path("tryon").glob("*.py"),*Path("tryon").glob("*.npy")]: shutil.copy(f,code)
shutil.copytree("tryon/models",code/"models",copy_function=os.link if os.path.splitdrive(work)[0]==os.path.splitdrive(ROOT)[0] else shutil.copy)
subprocess.run([sys.executable,"-B","experiments/cross-check/patch.py",str(code)],check=True)
sys.dont_write_bytecode=True; sys.path.insert(0,str(code))
import cv2, numpy as np; cv2.setNumThreads(1)
import body3d, kaggle_link, read_person as rp, prepare_necklace as pn, place_necklace as pl
kaggle_link.SAVED=ROOT/"tryon-data/kaggle-link.json"
IN,KEEP,OUT=ROOT/"tryon-data/test-photos/new-people",ROOT/"tryon-data/test-photos/new-people-3d",ROOT/"experiments/cross-check/new"
OUT.mkdir(exist_ok=True); KEEP.mkdir(exist_ok=True); N=ROOT/"tryon-data/necklaces/silver-blue-pendant"; rows=[]
def free():
    try: return int(subprocess.run(["powershell","-NoProfile","-Command","[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)"],capture_output=True,text=True).stdout)
    except ValueError: return 9999
def label(v,t):
    for c,w in (((255,255,255),5),((0,0,0),2)): cv2.putText(v,t,(10,625),0,.8,c,w)
    return v
def square(v): s=min(v.shape[:2]); return cv2.resize(v[:s,:s],(640,640),interpolation=cv2.INTER_AREA)
photos=[Path(p) for p in sys.argv[1:]] or sorted(p for p in IN.iterdir() if p.is_file())
print(len(photos),"photos")
for ph in photos:
    for _ in range(12):
        if free()>=2560: break
        time.sleep(5)
    else: sys.exit("stopped: less than 2.5 GB of memory is free")
    t=time.time()
    try:
        im=pn.load(ph)
        if im is None: print(ph.name,"| cannot be read as a picture"); continue
        key=hashlib.sha256(ph.read_bytes()).hexdigest()[:12]; o=work/key; rp.detect(ph,o); kept=KEEP/f"{key}.npz"
        if not kept.exists(): body3d.ask(im,o); shutil.copy(o/"body.npz",kept)
        shutil.copy(kept,o/"body.npz"); pics={}
        for name,limit in (("app now",1e9),("with check",body3d.APART_CM)):
            was,frame=body3d.APART_CM,body3d.reframe; body3d.APART_CM=limit
            if name=="app now": body3d.reframe=lambda *a:None
            notes=body3d.add(im,o); body3d.APART_CM,body3d.reframe=was,frame
            try: a=rp.extend(ph,o,o/f"area-{name}",pl.room(o,N)); pl.wear(a,N,o/name); pics[name]=square(cv2.imread(str(o/name/"result.png")))
            except SystemExit as e: print(ph.name,"| refused,",name+":",e,flush=True); pics[name]=square(cv2.imread(str(o/"crop.png"))); name_no=name; pics[name]=label(pics[name],""); cv2.putText(pics[name],"REFUSED",(180,330),0,2,(0,0,255),5)
        j=json.loads((o/"person.json").read_text()); u=j["px_per_cm"]; m=cv2.imread(str(o/"crop.png")); w,h=np.load(kept)["size"]; b=dict(np.load(kept))
        q=b["pred_vertices"][list(body3d.NECK)]+b["pred_cam_t"]; c3=(q[:,:2]/q[:,2:]*b["focal"]+(w/2,h/2))*im.shape[1]/w-j["crop_at"]; k=640/min(m.shape[:2]); m=square(m)
        for pts,col in (([j["ends_in_photo"][s] for s in ("hide_left","hide_right")],(0,200,0)),(c3,(0,130,255))):
            for p in pts: cv2.circle(m,tuple(int(v*k) for v in p),9,(255,255,255),-1); cv2.circle(m,tuple(int(v*k) for v in p),7,col,-1)
        cv2.imwrite(str(OUT/f"{ph.stem}.jpg"),np.hstack([label(m,"ends found"),label(pics["app now"],"app now"),label(pics["with check"],"with check")]))
        r=dict(photo=ph.name,apart_cm=j["ends_apart_cm"],how=j["ends_in_photo"]["hide_how"],replaced=[s for s,x in zip(("left","right"),j["hide_how"]) if x=="3D body"],iris=j["iris_scale"],notes=notes+rp.scale_doubt(j)); rows.append(r)
        print(ph.name,"| apart",r["apart_cm"],"| photo reading",r["how"],"| replaced",r["replaced"] or "none","| iris",r["iris"],"| %.0f s"%(time.time()-t),flush=True)
    except kaggle_link.NoAnswer as e: print(ph.name,"| no 3D body:",e,flush=True)
    except SystemExit as e: print(ph.name,"| refused:",e,flush=True)
(OUT/"summary.json").write_text(json.dumps(rows,indent=1)); shutil.rmtree(work,ignore_errors=True)
