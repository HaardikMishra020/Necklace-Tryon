"""How far behind the neck corner a necklace leaves view: distance from the chain end found in the photo, for points moved 0-6 cm back round the neck."""
import json,sys; sys.path[:0]=["experiments/collar3d","tryon","experiments/corner"]
import numpy as np, collar3d as c, read_person as rp
from pathlib import Path
from corner import people
F=np.load("experiments/collar3d/body_faces.npy"); B=np.arange(0,7); A={"near":[],"far":[]}
for n,(f,_) in people().items():
    d=np.load(f"experiments/sam3d/results/{n}.npz"); b={k:d["plain_"+k] for k in ("pred_vertices","pred_cam_t","pred_keypoints_3d","focal")}|{"size":d["size"]}; p=json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()); W=rp.load(f).shape[1]
    ch=c.Chest(b,F); down=ch.down(b); back=np.cross(ch.x,down); back*=np.sign(-(back@ch.out)); back/=np.linalg.norm(back); turn=np.degrees(np.arctan2(ch.x[2],ch.x[0])); r=[]
    for i,s in enumerate(("hide_left","hide_right")):
        q=ch.v[c.NECK[i]]+back*B[:,None]/100; e=(ch.picture(q,W,p["crop_at"])-p[s])/p["px_per_cm"]; r.append(e); near=(turn<0)==(i==1)
        if abs(turn)>8: A["near" if near else "far"].append(np.linalg.norm(e,axis=1))
    print(n,"turn %.0f"%turn,"corner F %.1f fit %.1f cm"%tuple(100*np.array([(ch.v[c.NECK[1]]-ch.o)@ch.out,ch.terms(*[np.array(v) for v in ch.neck[1]])@ch.fit])),"| left x:",r[0][::2,0].round(1),"| right x:",r[1][::2,0].round(1))
for k,v in A.items(): print(k,"side, mean miss for 0..6 cm back:",np.mean(v,0).round(2))
