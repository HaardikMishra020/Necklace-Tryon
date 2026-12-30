"""Close-ups of the marked neck points, to judge them by eye: zoom.py [SEED]"""
import zipfile,json,random,sys,cv2,numpy as np; from pathlib import Path
H=Path("tryon-data/neck-points"); z=zipfile.ZipFile(H/"train-pack.zip"); P=json.loads(z.read("points.json"))["photos"]; T=[]
for o in random.Random(int(sys.argv[1]) if len(sys.argv)>1 else 11).sample([o for o in P if (None in o["hidden_by"])==(len(sys.argv)>2)],24):
    im=cv2.imdecode(np.frombuffer(z.read(f"photos/{o['id']}.jpg"),np.uint8),1); E=[np.array(o[s])*1.5 for s in("left","right") if o[s]]; c=np.mean(E,0); h=max(np.linalg.norm(E[-1]-E[0])*.95,150)
    k=400/(2*h); v=cv2.warpAffine(im,np.float32([[k,0,200-c[0]*k],[0,k,200-c[1]*k]]),(400,400),flags=cv2.INTER_CUBIC,borderValue=(255,0,255))
    for p in E: q=tuple(int(t) for t in (p-c)*k+200); cv2.circle(v,q,7,(255,255,255),2); cv2.circle(v,q,5,(0,220,0),2)
    s=f"{o['id']} {'/'.join(w or '-' for w in o['hidden_by'])}"
    for col,w in (((255,255,255),4),((0,0,0),1)): cv2.putText(v,s,(6,392),0,.5,col,w)
    T.append(v)
cv2.imwrite(str(H/"zoom.jpg"),np.vstack([np.hstack(T[i:i+6]) for i in range(0,24,6)]))
