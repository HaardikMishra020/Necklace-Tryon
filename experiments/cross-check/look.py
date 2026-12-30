"""Both readings of the neck ends on every person the page has read: green = photo search, orange = 3D body. Also how much further away the neck is than the eyes."""
import json, sys, cv2, numpy as np; from pathlib import Path
sys.path.insert(0,"tryon"); NECK=(3343,1596); T=[]
D=[p.parent for p in sorted(Path("tryon-data/people").glob("*/body.npz"))]
for d in D:
    j=json.loads((d/"person.json").read_text())
    if not j.get("photo_width"): print(d.name[:6],"no 3D line"); continue
    b=dict(np.load(d/"body.npz")); w,h=b["size"]; u=j["px_per_cm"]; W=j["photo_width"]
    q=b["pred_vertices"][list(NECK)]+b["pred_cam_t"]; c3=(q[:,:2]/q[:,2:]*b["focal"]+(w/2,h/2))*W/w-j["crop_at"]
    c2=np.array([j["hide_left"],j["hide_right"]],float); x=q[0]-q[1]; turn=np.degrees(np.arctan2(x[2],x[0])); turn=(turn+180)%360-180 if abs(turn)>90 else turn
    eyes=(b["pred_keypoints_3d"][1:3]+b["pred_cam_t"])[:,2].mean(); print(d.name[:6],"body turn %.0f"%turn,"head yaw",j["head_yaw_deg"],"apart",(np.linalg.norm(c3-c2,axis=1)/u).round(1),j["hide_how"],"neck farther than eyes: %.1f%%"%(100*(q[:,2].mean()/eyes-1)))
    im=cv2.imread(str(d/"crop.png")); k=520/im.shape[1]; im=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC)[:460]
    for c,col in ((c2,(0,200,0)),(c3,(0,130,255))):
        for p in c: cv2.circle(im,tuple(int(v) for v in p*k),9,(255,255,255),-1); cv2.circle(im,tuple(int(v) for v in p*k),7,col,-1)
    im=cv2.copyMakeBorder(im,0,460-im.shape[0],0,0,cv2.BORDER_CONSTANT); cv2.putText(im,d.name[:6],(8,450),0,.8,(255,255,255),4); cv2.putText(im,d.name[:6],(8,450),0,.8,(0,0,0),2); T.append(im)
while len(T)%3: T.append(T[0]*0+255)
cv2.imwrite("experiments/cross-check/ends.jpg",np.vstack([np.hstack(T[i:i+3]) for i in range(0,len(T),3)]))
