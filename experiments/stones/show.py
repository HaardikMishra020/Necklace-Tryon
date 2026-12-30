"""Shows the stones that are found. python show.py OUT NECKLACE_FOLDER..."""
import sys, json, cv2, numpy as np; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import stones
T=[]
for d in sys.argv[2:]:
    i=json.loads((Path(d)/"necklace.json").read_text()); p=cv2.imread(d+"/product.png",-1); f=stones.find(p[...,3],i["band_px"]); r=f[:,2]/i["band_px"]
    print(Path(d).name,len(f),"radius/band 10/50/90%%: %.2f %.2f %.2f"%tuple(np.percentile(r,[10,50,90])))
    q=(p[...,:3]*(p[...,3:]/255.)+np.array([170,200,170])*(1-p[...,3:]/255.)).astype(np.uint8)
    for x,y,a in f: cv2.circle(q,(int(x),int(y)),int(a),(0,0,255),3)
    k=640/max(q.shape[:2]); q=cv2.resize(q,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); z=np.full((640,640,3),255,np.uint8); z[:q.shape[0],:q.shape[1]]=q; T.append(z)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(T[k:k+3]) for k in range(0,len(T)//3*3,3)]))
