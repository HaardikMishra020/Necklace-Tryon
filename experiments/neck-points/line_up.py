"""Line every DeepFashion photo up by eyes and mouth, exactly as people_views.py does it for our own people. Writes frames.json; goes on where it stopped. line_up.py SECONDS"""
import sys,json,time,zipfile,cv2,numpy as np; from pathlib import Path
sys.path.insert(0,"tryon"); cv2.setNumThreads(1); import read_person as rp
class Keep:      # the face finder stays loaded instead of being opened again for every photo
    one=None; make=rp.vision.FaceLandmarker.create_from_options
    def create_from_options(o): Keep.one=Keep.one or Keep.make(o); return Keep
    def __enter__(self): return Keep.one
    def __exit__(self,*a): pass
class Vision:
    FaceLandmarkerOptions=rp.vision.FaceLandmarkerOptions
    class FaceLandmarker:
        def create_from_options(o): Keep.create_from_options(o); return Keep()
rp.vision=Vision
H=Path("tryon-data/deepfashion"); F=H/"frames.json"; D=json.loads(F.read_text()) if F.exists() else {}; z=zipfile.ZipFile(H/"deepfashion-pack.zip"); P=json.loads(z.read("points.json"))["photos"]; t=time.time(); src=Path("experiments/neck-points/people_views.py").read_text(encoding="utf-8"); exec(src[src.index("def frame(im):"):src.index("L=[]")])
E=[]
for p in P:
    if p["id"] in D and (len(E)>=15 or not D[p["id"]]): continue
    if time.time()-t>float(sys.argv[1]): break
    im=cv2.imdecode(np.frombuffer(z.read(f"photos/{p['id']}.jpg"),np.uint8),1); im=cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    try:
        M=frame(im); M[:,:2]*=2
        if p["id"] in D: E.append(float(np.abs(np.array(D[p["id"]])-M).max())); continue
        D[p["id"]]=np.round(M,4).tolist()
    except SystemExit: D[p["id"]]=None
F.write_text(json.dumps(D)); print(len(D),"of",len(P),"| no face found:",sum(v is None for v in D.values()),f"| {time.time()-t:.0f} s | largest change on 15 photos done before: {max(E):.4f}")
