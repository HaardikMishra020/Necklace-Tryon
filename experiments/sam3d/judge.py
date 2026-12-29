"""SAM 3D Body against the pass marks: its turn angle in the app's formula, and the middle of the chest read off the 3D body itself."""
import json, sys
sys.path.insert(0,"tryon"); sys.path.insert(0,"experiments/corner")
import numpy as np, cv2
from pathlib import Path
import place_necklace as pl, read_person as rp
from corner import people, REAL as ENDS
H=Path("experiments/sam3d/results"); NEED=dict(p2=-1.5,p3=.6,p4=-.9,p5=-.1,p6=1.4,p7=0,w2=-.3,w5=3.5,w6=-6.7,w7=0,w8=-.1)
MARK={"p2":800,"p3":2606,"p4":1000,"p5":1102,"p6":416,"p7":480*.888+1431}
src=Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")])
info=json.loads(Path("tryon-data/necklaces/pendant-wood/necklace.json").read_text())
R=lambda n:np.load(H/f"{n}.npz")
# the middle line: the same mesh points on every body; found on the two straightest people, front of the body only
faces=np.load(H/"faces.npy"); mid=None
for n in ("p3","w4","w3"):
    d=R(n); v,k=d["plain_pred_vertices"],d["plain_pred_keypoints_3d"]; a=k[67]-k[68]; a/=np.linalg.norm(a); c=(k[67]+k[68]+k[9]+k[10])/4; up=(k[67]+k[68])/2-(k[9]+k[10])/2; up/=np.linalg.norm(up); f=np.cross(a,up); f*=-np.sign(f[2])
    q=v-c; hip=((k[9]+k[10])/2-c)@up; top=((k[67]+k[68])/2-c)@up; ok=(abs(q@a)<.012)&(q@f>.0)&(q@up<top+.05)&(q@up>hip+.12); mid=ok if mid is None else mid&ok
# the band holds a side column too: a true middle point sits as far from the left arm's points as from the right's on both the plain and the mirrored body
side=[]
for n in ("p3","w4","w3","p5","w1"):
    for z,sg in (("plain",1),("mirror",-1)):
        d=R(n); v,k=d[f"{z}_pred_vertices"],d[f"{z}_pred_keypoints_3d"]; a=k[67]-k[68]; a/=np.linalg.norm(a); side.append((v-(k[67]+k[68]+k[9]+k[10])/4)@a)
off=np.mean(side,0); print("columns, cm from the middle:",np.unique(np.round(off[mid]*100,1),return_counts=True)); mid=mid&(abs(off-np.median(off[mid][abs(off[mid])<.004]) )<.0035)
mid=np.flatnonzero(mid); np.save("experiments/sam3d/middle_points.npy",mid); print(len(mid),"middle-line points on the mesh")
E1,E2,E3=[],[],[]; T=[]
P=people()
for n in NEED:
    f,g=P[n]; im=rp.load(f)[...,:3]; d=R(n); w,h=d["size"]; s=im.shape[1]/w; app=json.loads((Path(g)/"person.json").read_text()); ppc=app["px_per_cm"]; at=np.array(app["crop_at"])
    if n in MARK: c=pl.place(info,{**app,"body_turn_deg":0},38.0)[1]; low=np.array([MARK[n],c[:,1].max()+at[1]])
    else: r=np.array(REAL[n],float)*app["crop_px"]/800+at; low=r[r[:,1].argmax()]
    k=d["plain_pred_keypoints_3d"]; yaw=float(np.degrees(np.arctan2(k[67][2]-k[68][2],k[67][0]-k[68][0]))); out={}
    for z in ("plain","long","mirror"):
        p=d[f"{z}_pred_vertices"][mid]+d[f"{z}_pred_cam_t"]; p=p[:,:2]/p[:,2:]*d[f"{z}_focal"]+(w/2,h/2)
        if z=="mirror": p[:,0]=w-p[:,0]
        p=p*s; p=p[np.argsort(p[:,1])]; near=abs(p[:,1]-low[1])<1.2*ppc; x=p[near,0].mean() if near.any() else p[abs(p[:,1]-low[1]).argmin(),0]; out[z]=(x-low[0])/ppc
        if z=="plain": line=p
    m=5.5*np.sin(np.radians(yaw)); now=5.5*np.sin(np.radians(app["body_turn_deg"])); E1.append(now-NEED[n]); E2.append(m-NEED[n]); E3.append(out["plain"])
    print(f"{n}: need {NEED[n]:+.1f} | app gives {now:+.1f} (off {now-NEED[n]:+.1f}) | 3D angle {yaw:+.0f} gives {m:+.1f} (off {m-NEED[n]:+.1f}) | chest middle vs real pendant: "+" ".join(f"{a} {b:+.1f}" for a,b in out.items()))
    b=im.copy(); t=max(3,int(ppc*.18)); [cv2.circle(b,tuple(map(int,q)),t,(255,120,0),-1) for q in line]; cv2.circle(b,tuple(map(int,low)),2*t,(0,255,255),-1); cv2.circle(b,tuple(map(int,low)),2*t,(0,0,0),t//2+1)
    o=app["crop_px"]; x0,y0=max(0,at[0]),max(0,at[1]); b=cv2.resize(b[y0:y0+int(o*1.15),x0:x0+int(o*1.15)],(420,420)); cv2.putText(b,n,(6,410),0,1,(255,255,255),5); cv2.putText(b,n,(6,410),0,1,(0,0,0),2); T.append(b)
    v=d["plain_pred_vertices"]; up=(k[67]+k[68])/2-(k[9]+k[10])/2; up/=np.linalg.norm(up); a=k[67]-k[68]; front=np.cross(a,up); front/=np.linalg.norm(front); front*=1 if (v[mid].mean(0)-v.mean(0))@front>0 else -1
    print(f"     torso leans {np.degrees(np.arccos(np.clip(-up[1],-1,1))):.0f} degrees from upright; chest faces {np.degrees(np.arcsin(front[1])):+.0f} degrees downwards")
A=lambda e:(round(float(np.abs(e).mean()),2),round(float(np.abs(e).max()),1))
print("average and most off: app",A(E1),"| 3D angle in the app's formula",A(E2),"| chest middle",A(E3))
T.append(np.full((420,420,3),255,np.uint8)); cv2.imwrite("experiments/sam3d/middle.jpg",np.vstack([np.hstack(T[i:i+4]) for i in (0,4,8)]))

no7=[i for i,n in enumerate(NEED) if n!="p7"]; print("without p7: app",A(np.array(E1)[no7]),"| angle",A(np.array(E2)[no7]),"| chest middle",A(np.array(E3)[no7])); w=[i for i,n in enumerate(NEED) if n[0]=="w"]; print("only real worn necklaces: app",A(np.array(E1)[w]),"| angle",A(np.array(E2)[w]),"| chest middle",A(np.array(E3)[w]))
# chain ends: one mesh point per side, chosen on four people and tried on the fifth
W=list(ENDS); D=[]
for n in W:
    f,g=P[n]; im=rp.load(f); d=R(n); w_,h_=d["size"]; app=json.loads((Path(g)/"person.json").read_text()); p=d["plain_pred_vertices"]+d["plain_pred_cam_t"]; p=(p[:,:2]/p[:,2:]*d["plain_focal"]+(w_/2,h_/2))*im.shape[1]/w_
    D.append([np.linalg.norm(p-(np.array(q)*app["crop_px"]/800+app["crop_at"]),axis=1)/app["px_per_cm"] for q in ENDS[n]])
D=np.array(D); e=[]
for i,n in enumerate(W):
    rest=np.delete(D,i,0).mean(0); got=[D[i,s,rest[s].argmin()] for s in (0,1)]; e+=got; print("ends from the 3D body",n,np.round(got,1))
print("average",round(np.mean(e),2),"most",round(max(e),1))
