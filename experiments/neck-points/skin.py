"""How light or dark is the skin in both packs? Individual typology angle from the skin colour; lighting shifts it, so only a rough count."""
import json,zipfile,cv2,numpy as np; cv2.setNumThreads(1)
for name,f,labels,step in(("DeepFashion","tryon-data/deepfashion/deepfashion-pack.zip",(14,15),2),("portraits","tryon-data/neck-points/train-pack.zip",(1,2),2)):
    z=zipfile.ZipFile(f); A=[]
    for p in json.loads(z.read("points.json"))["photos"][::step]:
        m=cv2.imdecode(np.frombuffer(z.read(f"maps/{p['id']}.png"),np.uint8),0); im=cv2.imdecode(np.frombuffer(z.read(f"photos/{p['id']}.jpg"),np.uint8),cv2.IMREAD_REDUCED_COLOR_2 if step and name=="portraits" else 1); m=cv2.resize(m,im.shape[1::-1],interpolation=cv2.INTER_NEAREST); L,a,b=np.median(cv2.cvtColor((im/255).astype(np.float32),cv2.COLOR_BGR2LAB)[np.isin(m,labels)],0); A.append(np.degrees(np.arctan2(L-50,b)))
    A=np.array(A); print(name,len(A),"photos |",{n:f"{100*((A>lo)&(A<=hi)).mean():.0f}%" for n,lo,hi in(("light",41,999),("medium",28,41),("tan",10,28),("brown",-30,10),("dark",-999,-30))})
