"""Step 1 (app's Python): line every person's face up as in the training photos, with the app's and the cross-check's ends. people_views.py CODE OUT"""
import sys,json,shutil,tempfile,hashlib,cv2,numpy as np; from pathlib import Path
sys.path.insert(0,sys.argv[1]); cv2.setNumThreads(1); import body3d,read_person as rp,prepare_necklace as pn
OUT=Path(sys.argv[2]); OUT.mkdir(parents=True,exist_ok=True); src=Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")])
NEW={"elegant":[(158,545),(141,580),(143,610),(152,640),(185,685),(235,697),(280,680),(320,648),(385,590),(402,538)],"images (2)":[(163,315),(170,330),(195,350),(237,365),(262,340),(288,305),(298,283)],"images (5)":[(84,228),(110,262),(140,300),(165,335),(190,375),(196,340),(204,290),(206,250)]}
def frame(im):
    """The face lined up the way CelebA-HQ does it (eyes and mouth), as a 2x3 matrix from the photo to a 512 x 512 picture."""
    f=rp.find_face(im)[0][:,:2]; a,b=sorted((f[468],f[473]),key=lambda p:p[0]); eye=(a+b)/2; across=b-a; down=(f[61]+f[291])/2-eye; x=across-np.array([-down[1],down[0]]); x/=np.hypot(*x); x*=max(np.hypot(*across)*2,np.hypot(*down)*1.8); y=np.array([-x[1],x[0]]); c=eye+down*.1
    return cv2.getAffineTransform(np.float32([c-x-y,c+x-y,c-x+y]),np.float32([[0,0],[512,0],[0,512]]))
L=[]
for n in REAL: L.append((n,Path(f"experiments/worn/photos/{n}.jpg")))
for p in sorted(Path("tryon-data/test-photos/new-people").iterdir()): L.append((next((k for k in NEW if p.stem.startswith(k)),p.stem[:11]),p))
for i in range(1,8): L.append((f"p{i}",next(Path(f"tryon-data/tests/people/p{i}").glob("photo.*"))))
R={}
for n,ph in L:
    im=pn.load(ph)[...,:3]; o=Path(tempfile.mkdtemp())/"x"; real=None
    if n in REAL:
        ref=json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); real=np.array(REAL[n],float)*ref["crop_px"]/800+ref["crop_at"]; shutil.copytree(f"experiments/corner/read/{n}",o); z=np.load(f"experiments/sam3d/results/{n}.npz"); np.savez(o/"body.npz",**{k.replace("plain_",""):z[k] for k in z.files if not k.startswith(("long_","mirror_"))}); u=ref["px_per_cm"]
    else:
        rp.detect(ph,o); real=np.array(NEW[n],float) if n in NEW else None; u=json.loads((o/"person.json").read_text())["px_per_cm"]
        shutil.copy(f"tryon-data/tests/people/{n}/body.npz" if n[0]=="p" and n[1:].isdigit() else f"tryon-data/test-photos/new-people-3d/{hashlib.sha256(ph.read_bytes()).hexdigest()[:12]}.npz",o/"body.npz")
    ends=lambda:(np.array([j["hide_left"],j["hide_right"]],float)+j["crop_at"]).tolist()
    j=json.loads((o/"person.json").read_text()); app=ends(); body3d.add(pn.load(ph),o); j=json.loads((o/"person.json").read_text()); check=ends(); shutil.rmtree(o.parent)
    M=frame(im); big=max(1.0,512/ (np.linalg.norm(M[0,:2])*0+512)); S=np.array(M); view=cv2.warpAffine(im,S,(512,640),flags=cv2.INTER_AREA if np.linalg.norm(M[0,:2])<1 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); cv2.imwrite(str(OUT/f"{n}.png"),view)
    if real is not None:
        hole=np.zeros(im.shape[:2],np.uint8); cv2.polylines(hole,[np.int32(real)],False,255,max(3,int(1.3*u))); hole=cv2.warpAffine(hole,S,(512,640)); cv2.imwrite(str(OUT/f"{n}-bare.png"),cv2.inpaint(view,(hole>100).astype(np.uint8),5,cv2.INPAINT_TELEA))
    R[n]=dict(M=M.tolist(),ppc=u,app=app,check=check,real=None if real is None else [real[0].tolist(),real[-1].tolist()]); print(n,end=" ",flush=True)
(OUT/"people.json").write_text(json.dumps(R))
# the lining-up itself, on training photos that are lined up already
import zipfile; z=zipfile.ZipFile("tryon-data/neck-points/train-pack.zip"); D=[]
for p in json.loads(z.read("points.json"))["photos"][::110]:
    im=cv2.resize(cv2.imdecode(np.frombuffer(z.read(f"photos/{p['id']}.jpg"),np.uint8),1),(512,512))
    try: q=np.array([p["left"] or p["right"]]); M=frame(im); D.append(np.linalg.norm(q@M[:,:2].T+M[:,2]-q)/20.1)
    except SystemExit: pass
print("\nlining-up differs by %.2f cm at the neck (middle of %d photos), most %.2f"%(np.median(D),len(D),max(D)))
