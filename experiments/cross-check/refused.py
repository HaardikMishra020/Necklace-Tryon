"""Why was 71fnx refused, and does the check get it through? Uses the saved 3D body. refused.py CODE"""
import sys,json,shutil,tempfile,hashlib,cv2,numpy as np; from pathlib import Path
sys.path.insert(0,sys.argv[1]); cv2.setNumThreads(1); import body3d,read_person as rp,prepare_necklace as pn,place_necklace as pl
ph=next(Path("tryon-data/test-photos/new-people").glob("71fnx*")); im=pn.load(ph)[...,:3]; key=hashlib.sha256(ph.read_bytes()).hexdigest()[:12]; o=Path(tempfile.mkdtemp()); rp.detect(ph,o); shutil.copy(f"tryon-data/test-photos/new-people-3d/{key}.npz",o/"body.npz")
note=body3d.add(im,o); j=json.loads((o/"person.json").read_text()); print("apart",j["ends_apart_cm"],j["ends_in_photo"],"px/cm",j["px_per_cm"],"neck width cm",j["neck_width_px"]/j["px_per_cm"],"yaw",j["head_yaw_deg"],"iris",j["iris_scale"],"after",j["hide_left"],j["hide_right"],note)
b=dict(np.load(o/"body.npz")); q=b["pred_vertices"][list(body3d.NECK)]+b["pred_cam_t"]; w,h=b["size"]; c3=(q[:,:2]/q[:,2:]*b["focal"]+(w/2,h/2))*im.shape[1]/w-j["crop_at"]; print("3D corners",c3.round(),"crop",j["crop_px"])
m=cv2.imread(str(o/"crop.png")); k=640/m.shape[1]; m=cv2.resize(m,(640,640))
for pts,c in (([j["ends_in_photo"][s] for s in("hide_left","hide_right")],(0,200,0)),(c3,(0,130,255))):
    for p in pts: cv2.circle(m,tuple(int(v*k) for v in p),9,(255,255,255),-1); cv2.circle(m,tuple(int(v*k) for v in p),7,c,-1)
row=[m]; N=Path("tryon-data/necklaces/silver-blue-pendant")
try:
    a=rp.extend(ph,o,o/"a",pl.room(o,N)); pl.wear(a,N,o/"out"); r=cv2.imread(str(o/"out/result.png")); s=min(r.shape[:2]); row.append(cv2.resize(r[:s,:s],(640,640)))
except SystemExit as e: print("with check:",e)
cv2.imwrite("experiments/cross-check/new/71fnx.jpg",np.hstack(row))
