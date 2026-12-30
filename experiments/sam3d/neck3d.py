"""Do the 3D body's neck corners and scale agree with real worn necklaces and with the photo? Only measures."""
import json, sys, cv2, numpy as np; from pathlib import Path
sys.path.insert(0,"tryon"); from prepare_necklace import load
import re
src=Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")])
NECK=(3343,1596)
def see(b,i,width,at):
    w,h=b["size"]; q=b["pred_vertices"][list(i)]+b["pred_cam_t"]; return (q[:,:2]/q[:,2:]*b["focal"]+(w/2,h/2))*width/w-at, q
def scale(b,width,ppc):
    q=see(b,NECK,width,(0,0))[1]; return b["focal"]/q[:,2].mean()*width/b["size"][0]/100/ppc
A,B,C=[],[],[]
def file(n):
    f=[p for p in Path("experiments/sam3d").rglob("*.npz") if re.search(rf"(^|[^a-z0-9]){n}([^0-9]|$)",p.stem)]; return f[0] if f else None
def photo(n):
    f=[p for r in("experiments/worn/photos","tryon-data/worn-photos") for p in Path(r).glob("*") if p.stem==n]; return f[0] if f else None
for n,real in REAL.items():
    f,ph=file(n),photo(n)
    if not f or not ph: print(n,"missing",f,ph); continue
    b={k.replace('plain_',''):v for k,v in np.load(f).items() if not k.startswith(('long_','mirror_'))}; W=load(ph).shape[1]
    old=json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); new=json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()); u=old["px_per_cm"]; k=old["crop_px"]/800
    r=np.array([real[0],real[-1]],float)*k+old["crop_at"]; c3=see(b,NECK,W,(0,0))[0]; c2=np.array([new["hide_left"],new["hide_right"]],float)+new["crop_at"]
    d3,d2=np.linalg.norm(c3-r,axis=1)/u,np.linalg.norm(c2-r,axis=1)/u; A+=list(d3); B+=list(d2)
    print(n,"cm from the real ends: 3D",d3.round(1),"photo search",d2.round(1),"| the two apart",(np.linalg.norm(c3-c2,axis=1)/u).round(1),"| 3D scale / eye scale %.2f"%scale(b,W,u))
print("average: 3D %.2f (most %.1f), photo %.2f (most %.1f)"%(np.mean(A),max(A),np.mean(B),max(B)))
for p in sorted(Path("tryon-data/people").glob("*/body.npz")):
    j=json.loads((p.parent/"person.json").read_text()); b=dict(np.load(p)); 
    if not j.get("photo_width"): continue
    u=j["px_per_cm"]; c3=see(b,NECK,j["photo_width"],j["crop_at"])[0]; c2=np.array([j["hide_left"],j["hide_right"]],float); s=scale(b,j["photo_width"],u); C.append(s)
    print(p.parent.name[:6],"apart",(np.linalg.norm(c3-c2,axis=1)/u).round(1),j["hide_how"],"yaw",j["head_yaw_deg"],"scale ratio %.2f"%s,"corner width cm 3D %.1f"%(100*np.linalg.norm(b["pred_vertices"][NECK[0]]-b["pred_vertices"][NECK[1]])))
print("3D scale / eye scale: middle %.2f, from %.2f to %.2f"%(np.median(C),min(C),max(C)))
