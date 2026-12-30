"""What lies round each 3D neck corner: share of clothes, skin, hair within 0.4 cm, and how far bare skin runs on outward at that height. around.py CODE"""
import sys,json,hashlib,tempfile,shutil,cv2,numpy as np; from pathlib import Path
sys.path.insert(0,sys.argv[1]); cv2.setNumThreads(1); import body3d,read_person as rp,prepare_necklace as pn
from mediapipe.tasks.python import vision
D=Path("tryon-data/test-photos/new-people"); S=[(p.stem[:11],p,np.load(f"tryon-data/test-photos/new-people-3d/{hashlib.sha256(p.read_bytes()).hexdigest()[:12]}.npz"),"") for p in sorted(D.iterdir())]
S+=[(n,next(Path(f"tryon-data/tests/people/{n}").glob("photo.*")),np.load(f"tryon-data/tests/people/{n}/body.npz"),"") for n in ("p1","p2","p3","p4","p5","p6","p7")]
S+=[(n,Path(f"experiments/worn/photos/{n}.jpg"),np.load(f"experiments/sam3d/results/{n}.npz"),"plain_") for n in ("w2","w5","w6","w7","w8")]
opt=vision.ImageSegmenterOptions(base_options=rp.base("selfie_multiclass_256x256.tflite"),output_confidence_masks=True,output_category_mask=False)
with vision.ImageSegmenter.create_from_options(opt) as model:
    for n,ph,b,pre in S:
        im=pn.load(ph)[...,:3]; face,yaw,eyes=rp.find_face(im); u=3.46*eyes/22; w,h=b["size"]; q=b[pre+"pred_vertices"][list(body3d.NECK)]+b[pre+"pred_cam_t"]; c=(q[:,:2]/q[:,2:]*b[pre+"focal"]+(w/2,h/2))*im.shape[1]/w
        side=22*u; crop,x,y,size=rp.cut(im,c[:,0].mean(),c[:,1].mean()-.275*side,side); L=rp.segment(model,crop); out=[]
        for k in (0,1):
            px,py=(c[k]-(x,y)); yy,xx=np.ogrid[:crop.shape[0],:crop.shape[1]]; m=(xx-px)**2+(yy-py)**2<(max(.4*u,2))**2
            if not m.any(): out.append("outside"); continue
            row=L["skin"][int(np.clip(py,0,size-1))]>.5; i=int(np.clip(px,0,size-1)); s=(-1,1)[k]; run=0
            while 0<=i<size and row[i]: i+=s; run+=1
            past=min(max(i+s*int(.5*u),0),size-1); z=int(np.clip(py,0,size-1)); beyond=max(("hair","clothes"),key=lambda t:L[t][z,past]); beyond=beyond if L[beyond][z,past]>.4 else "skin" if L["skin"][z,past]>.4 else "background"
            out.append("clothes %.2f skin %.2f hair %.2f, bare skin on for %.1f cm then %s"%(*[L[t][m].mean() for t in ("clothes","skin","hair")],run/u,beyond))
        print(f"{n:12} L {out[0]}\n{'':12} R {out[1]}",flush=True)
