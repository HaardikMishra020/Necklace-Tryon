import sys,json,cv2,numpy as np,tempfile,shutil; from pathlib import Path
sys.path.insert(0,sys.argv[1]); import body3d,read_person as rp,prepare_necklace as pn
ph=next(Path("tryon-data/tests/people/p4").glob("photo.*")); im=pn.load(ph)[...,:3]; o=Path(tempfile.mkdtemp()); rp.detect(ph,o); shutil.copy("tryon-data/tests/people/p4/body.npz",o); body3d.add(pn.load(ph),o); j=json.loads((o/"person.json").read_text())
s=json.loads(next(Path("tryon-data/people").glob("5e3d39*/person.json")).read_text()); print("fresh",j["ends_in_photo"],j["crop_at"],j["px_per_cm"],"| page's saved reading",s["reading"],s["hide_left"],s["hide_right"],s["hide_how"],s["crop_at"])
print("same body:",np.allclose(np.load(o/"body.npz")["pred_vertices"],np.load(next(Path("tryon-data/people").glob("5e3d39*/body.npz")))["pred_vertices"]))
a=np.array(j["crop_at"]); v=im.copy(); u=j["px_per_cm"]; f=j["ends_in_photo"]; r=int(.22*u)
for p,c in ((f["hide_left"],(0,200,0)),(f["hide_right"],(0,200,0)),(j["hide_left"],(0,130,255))): cv2.circle(v,tuple(int(x) for x in np.array(p)+a),r,(255,255,255),-1); cv2.circle(v,tuple(int(x) for x in np.array(p)+a),int(r*.75),c,-1)
x,y=np.maximum(a-int(3*u),0); q=v[y:y+int(24*u),x:x+int(28*u)]; ref=cv2.imread("tryon-data/tests/approved/pendant-turned/full.png")[y:y+int(24*u),x:x+int(28*u)]
g=lambda i:cv2.resize(i,(int(i.shape[1]*800/i.shape[0]),800),interpolation=cv2.INTER_AREA); cv2.imwrite("experiments/cross-check/p4.jpg",np.hstack([g(q),g(ref)]))
