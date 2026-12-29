"""Which surface points of the 3D body are the neck-shoulder corners? The same on every body: taken from people facing the camera, checked on the rest."""
import json,sys; sys.path[:0]=["tryon","experiments/corner"]
import numpy as np, read_person as rp
from pathlib import Path
from corner import people
MID=[*range(2852,2856),*range(5681,5715)]; D={}
for n,(f,_) in people().items():
    d=np.load(f"experiments/sam3d/results/{n}.npz"); p=json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()); w,h=d["size"]; W=rp.load(f).shape[1]
    q=d["plain_pred_vertices"]+d["plain_pred_cam_t"]; fl=(q[:,:2]/q[:,2:]*d["plain_focal"]+(w/2,h/2))*W/w-p["crop_at"]; D[n]=(q,fl/p["px_per_cm"],np.array([p["hide_left"],p["hide_right"]])/p["px_per_cm"],d["plain_pred_keypoints_3d"]+d["plain_pred_cam_t"])
front=["p1","p3","p5","w8","w10"]; I=[]
for s in (0,1):
    e=np.mean([np.linalg.norm(D[n][1]-D[n][2][s],axis=1)+1e3*(np.linalg.norm(D[n][0]-D[n][3][69],axis=1)>.16) for n in front],0); I.append(int(e.argmin())); print("side",s,"best",np.argsort(e)[:6],np.sort(e)[:3].round(2))
for n,(q,fl,c,j) in D.items():
    L,R=q[I]; print(n,"miss cm L/R",np.linalg.norm(fl[I]-c,axis=1).round(1),"neck width cm %.1f"%(100*np.linalg.norm(R-L)),"turn deg %.0f"%np.degrees(np.arctan2((R-L)[2],(R-L)[0])),"middle off-centre cm %.1f"%(100*np.dot(q[MID[0]]-(L+R)/2,(R-L)/np.linalg.norm(R-L))))
