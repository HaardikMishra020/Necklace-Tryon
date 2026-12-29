import numpy as np, cv2
from pathlib import Path
H=Path("experiments/sam3d/results"); T=[]
for n in [f"p{i}" for i in range(1,8)]+[f"w{i}" for i in range(1,11)]:
    if not (H/f"{n}.npz").exists(): print(n,"missing"); continue
    d=np.load(H/f"{n}.npz"); w,h=d["size"]; row=[]
    if n=="p1": print({k:d[k].shape for k in d.files if k.startswith("plain")}); k=d["plain_pred_keypoints_3d"]; print("points 5 6 9 10 67 68 69:",np.round(k[[5,6,9,10,67,68,69]],2).tolist())
    for r in ("plain","long","mirror"):
        k=d[f"{r}_pred_keypoints_3d"]
        yaw=lambda a,b: float(np.degrees(np.arctan2(k[a][2]-k[b][2],k[a][0]-k[b][0])))*(-1 if r=="mirror" else 1)
        row+=[round(yaw(5,6)),round(yaw(67,68)),round(yaw(9,10))]
    print(n,(int(w),int(h)),"turn (shoulders, acromion, hips): plain",row[:3],"long",row[3:6],"mirror",row[6:],"cam",np.round(d["plain_pred_cam_t"],2))
    v=cv2.imread(str(H/f"{n}.jpg")); s=min(400/v.shape[0],330/v.shape[1]); v=cv2.resize(v,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    for i,c in ((5,(0,0,255)),(6,(255,0,0)),(67,(0,140,255)),(68,(255,160,0)),(69,(0,255,255))): cv2.circle(v,tuple(int(z*s) for z in d["plain_pred_keypoints_2d"][i]),5,c,-1)
    c=np.full((400,330,3),255,np.uint8); c[:v.shape[0],:v.shape[1]]=v; cv2.putText(c,n,(5,390),0,1,(255,255,255),5); cv2.putText(c,n,(5,390),0,1,(0,0,0),2); T.append(c)
while len(T)%6: T.append(np.full((400,330,3),255,np.uint8))
cv2.imwrite("experiments/sam3d/bodies.jpg",np.vstack([np.hstack(T[i:i+6]) for i in range(0,len(T),6)]))
