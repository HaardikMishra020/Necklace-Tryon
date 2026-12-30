"""Would the distance between the photo search and the 3D body have caught our known wrong ends? And the 3D scale at the eyes instead of at the neck."""
import json, cv2, numpy as np; from pathlib import Path
src=Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")])
M=json.load(open("experiments/cross-check/measured.json")); N=np.linalg.norm; rows=[]
for n,real in REAL.items():
    base=json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); u=base["px_per_cm"]; r=np.array([real[0],real[-1]],float)*base["crop_px"]/800+base["crop_at"]
    for name,where in (("oldest","read-old"),("older","read"),("now","corner")):
        f=Path(f"experiments/corner/read/{n}/person.json" if where=="corner" else f"experiments/worn/{where}/{n}/person.json")
        if not f.exists(): continue
        j=json.loads(f.read_text()); c=np.array([j["hide_left"],j["hide_right"]],float)+j["crop_at"]
        for k in (0,1): rows.append((name,n,"LR"[k],N(c[k]-r[k])/u,N(c[k]-np.array(M[n]["c3"])[k])/u))
bad=[r for r in rows if r[3]>=2]; good=[r for r in rows if r[3]<1.7]
print("wrong by 2 cm or more:",[(a,b,c,round(d,1),"apart",round(e,1)) for a,b,c,d,e in bad]); print("good ends:",len(good),"apart up to",round(max(r[4] for r in good),1))
P=[3.0,1.7,1.1,.5,.6,1.3,2.1,2.0,2.9,1.6,.4,.1,2.4,.4,1.1,2.3,1.8,1.0]       # the page's people, ends right by eye (look.py)
for t in (2,2.5,3.1,3.5): print("alarm over %.1f cm: catches %d of %d wrong ends, false alarms %d of %d"%(t,sum(r[4]>t for r in bad),len(bad),sum(r[4]>t for r in good)+sum(p>t for p in P),len(good)+len(P)))
S=[]
for n in M:
    z=np.load(f"experiments/sam3d/results/{n}.npz"); v=z["plain_pred_vertices"]+z["plain_pred_cam_t"]; k=z["plain_pred_keypoints_3d"]+z["plain_pred_cam_t"]
    S.append((M[n]["body"],M[n]["body"]*v[[3343,1596],2].mean()/k[1:3,2].mean(),M[n]["iris"])); 
S=np.array(S); print("3D scale against eye distance: at the neck %.2f, at the eyes %.2f (%.2f to %.2f); iris %.2f"%(np.median(S[:,0]),np.median(S[:,1]),S[:,1].min(),S[:,1].max(),np.median(S[:,2])))
big=[n for n in M if min(M[n]["iris_px"])>=20 and abs(M[n]["yaw"])<25]; print("iris, clear eyes only:",{n:round(M[n]["iris"],2) for n in big})
