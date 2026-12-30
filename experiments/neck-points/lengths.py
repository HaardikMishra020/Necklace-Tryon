"""Clean lengths for the fashion pack: photos with several chains lose their length, or become two correct rows (short and long chain on one neck). Writes deepfashion-pack-2.zip."""
import io,json,shutil,zipfile,cv2,numpy as np; from PIL import Image; from pathlib import Path
cv2.setNumThreads(1); H=Path("tryon-data/deepfashion"); z=zipfile.ZipFile(H/"deepfashion-pack.zip"); q=zipfile.ZipFile(H/"parsing.zip"); P={p["id"]:p for p in json.loads(z.read("points.json"))["photos"]}; many=[]; rows=[]; pairs={t["id"]:t for t in json.loads((H/"pairs.json").read_text()) if t["id"] in P}
for k,p in P.items():
    m=cv2.imdecode(np.frombuffer(z.read(f"maps/{k}.png"),np.uint8),0); u=p["px_per_cm"]; c,l,st,_=cv2.connectedComponentsWithStats((m==20).astype(np.uint8),connectivity=8); big=[s for s in st[1:] if s[4]>=25 and s[2]>3*u]
    # two pieces that lie one above the other, not one chain broken by hair
    over=[(a,b) for i,a in enumerate(big) for b in big[i+1:] if min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0])>.6*min(a[2],b[2])]; col=[(np.diff(np.r_[0,(m[:,x]==20).astype(int)])==1).sum() for x in range(int(p["face"][0]),int(p["face"][2]),3)]
    if over or np.median(col)>=2: many.append(k)
for k,t in pairs.items():
    m=np.array(Image.open(io.BytesIO(q.read(f"segm/{k}_segm.png")))); fy,fx=np.where(m==14); a,b=fx.min()-P[k]["face"][0],fy.min()-P[k]["face"][1]; small=cv2.imdecode(np.frombuffer(z.read(f"maps/{k}.png"),np.uint8),0)
    for d,E in(t["short"],t["long"]):
        e=[[int(x[0]-a),int(x[1]-b)] if x and o else None for x,o in zip(E,t["ok"])]; assert all(small[y[1],y[0]]==20 for y in e if y); rows.append(dict(id=k,drop_cm=d,px_per_cm=t["px_per_cm"],left=e[0],right=e[1],hidden_by=[x[2] if x and o else None for x,o in zip(E,t["ok"])]))
d=np.array([P[k]["drop_cm"] for k in P if k not in many and k not in pairs]); print(len(P),"photos |",len(many),"with several chains: length taken away, of these",len(pairs),"turned into",len(rows),"rows | one clean chain:",len(d),"of these choker",int((d<3).sum()),", 3-6 cm",int(((d>=3)&(d<6)).sum()),", at rest",int((d>=6).sum()))
o=H/"deepfashion-pack-2.zip"; shutil.copy(H/"deepfashion-pack.zip",o)
with zipfile.ZipFile(o,"a") as w: w.write(H/"frames.json","frames.json"); w.writestr("lengths.json",json.dumps(dict(unknown=[k for k in many if k not in pairs],pairs=rows)))
print(o.name,round(o.stat().st_size/1e6),"MB")
