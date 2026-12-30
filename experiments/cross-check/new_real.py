"""Neck ends on the new photos against the real chains (read off by eye), app now and with the check. new_real.py CODE"""
import sys,json,shutil,tempfile,hashlib,numpy as np; from pathlib import Path
sys.path.insert(0,sys.argv[1]); import body3d,read_person as rp,prepare_necklace as pn
R={"elegant*":((158,545),(402,538)),"images (2)*":((163,315),(298,283)),"images (5)*":((84,228),(206,250))}; A,B,C=[],[],[]
for pat,real in R.items():
    ph=next(Path("tryon-data/test-photos/new-people").glob(pat)); im=pn.load(ph); o=Path(tempfile.mkdtemp()); rp.detect(ph,o); shutil.copy(f"tryon-data/test-photos/new-people-3d/{hashlib.sha256(ph.read_bytes()).hexdigest()[:12]}.npz",o/"body.npz"); body3d.add(im,o); j=json.loads((o/"person.json").read_text()); b=dict(np.load(o/"body.npz")); w,h=b["size"]
    q=b["pred_vertices"][list(body3d.NECK)]+b["pred_cam_t"]; c3=(q[:,:2]/q[:,2:]*b["focal"]+(w/2,h/2))*im.shape[1]/w; at,u=np.array(j["crop_at"]),j["px_per_cm"]
    e=lambda p:np.linalg.norm(np.array(p,float)-real,axis=1)/u
    f=j["ends_in_photo"]; a,k,d=e(np.array([f["hide_left"],f["hide_right"]])+at),e(np.array([j["hide_left"],j["hide_right"]])+at),e(c3); A+=[*a];B+=[*k];C+=[*d]
    print(ph.stem[:14],"px/cm %.1f"%u,"| app now",a.round(1),"| with check",k.round(1),"| 3D body alone",d.round(1),"yaw",j["head_yaw_deg"]); shutil.rmtree(o)
for n,v in (("app now",A),("with check",B),("3D alone",C)): print(n,"average %.1f worst %.1f"%(np.mean(v),max(v)))
