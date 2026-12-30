"""Does the length of the chain move the neck points, and does the trained model miss in that direction? Heights in cm, down is plus."""
import sys,json,zipfile,zlib,time,cv2,numpy as np,torch; sys.path.insert(0,"experiments/neck-points"); from neck_model import Net,ready
torch.set_num_threads(2); cv2.setNumThreads(1); z=zipfile.ZipFile("tryon-data/neck-points/train-pack.zip"); P=json.loads(z.read("points.json"))["photos"]; U=20.1; net=Net(); rows=[]; t=time.time()
for p in P:
    m=cv2.imdecode(np.frombuffer(z.read(f"maps/{p['id']}.png"),np.uint8),0); c=m==5; ys=np.where(c.any(1))[0]; ends=[p[s] for s in("left","right") if p[s]]; y=np.mean([e[1] for e in ends]); face=np.where((m==1).any(1))[0]
    if not len(face): continue
    part=zlib.crc32(str(p["id"]).encode())%100; miss=np.nan
    if part<24 and time.time()-t<75:
        im=cv2.resize(cv2.imdecode(np.frombuffer(z.read(f"photos/{p['id']}.jpg"),np.uint8),1),(512,512)); im=cv2.inpaint(im,cv2.dilate(c.astype(np.uint8),np.ones((9,9))),5,cv2.INPAINT_TELEA); q,_,_=net(ready(cv2.resize(im[:,64:448],(336,448),interpolation=cv2.INTER_AREA))[None]); miss=np.mean([(q[0,i,1]*512-p[s][1])/U for i,s in enumerate(("left","right")) if p[s]])
    rows.append((p["id"],(y-face.max())/U,(ys.max()-y)/U,ys.max()>=508,len(ends)==2,miss,(512-y)/U))
r=np.array(rows,float); below,drop,cut,both,miss,room=r[:,1:].T; cut=cut>0
print(len(r),"photos; chain runs out of the picture, length unknown: %d (%.0f%%)"%(cut.sum(),100*cut.mean()))
full=~cut; print("whole chain seen: drop below the ends, 10/50/90%%: %s cm"%np.percentile(drop[full],[10,50,90]).round(1))
for name,s in (("short, drop under 2 cm",full&(drop<2)),("middle, 2 to 4 cm",full&(drop>=2)&(drop<4)),("4 cm or more, whole",full&(drop>=4)),("runs out of the picture",cut)):
    v=s&np.isfinite(miss); print(f"{name:26} {s.sum():5} photos | ends below the chin (middle) {np.median(below[s]):5.2f} cm | model misses in height: {np.mean(miss[v]):+.2f} cm on average, {np.median(miss[v]):+.2f} middle ({v.sum()} unseen photos)")
s=full&np.isfinite(miss); print("drop against end height: r=%.2f; drop against the model's miss: r=%.2f (%d)"%(np.corrcoef(drop[full],below[full])[0,1],np.corrcoef(drop[s],miss[s])[0,1],s.sum()))
# our own people: height of model and app against the real ends
R=json.load(open("tryon-data/neck-points/people/people.json"))
print("our people, app's points against real ends in height:",{n:((np.array(v['app'])[:,1]-np.array(v['real'])[:,1])/v['ppc']).round(1).tolist() for n,v in R.items() if v["real"]})
