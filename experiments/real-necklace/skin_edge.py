"""Does the model we already use see the neck's skin edge? Outlines of its skin, clothes and hair on p7."""
import cv2, numpy as np
P="tryon-data/people/5e6d2507776f/"; z=np.load(P+"layers.npz"); im=cv2.imread(P+"crop.png"); k=1000/im.shape[0]
print({n:(z[n].shape,z[n].dtype,float(z[n].max())) for n in z.files})
v=cv2.resize(im,(1000,1000)); cols={"skin":(0,230,0),"body":(0,230,0),"clothes":(255,120,0),"hair":(0,0,255)}
for n in z.files:
    m=z[n]
    if m.ndim!=2 or n not in cols: continue
    m=(m>m.max()/2).astype(np.uint8); m=cv2.resize(m,(1000,1000),interpolation=cv2.INTER_NEAREST)
    cv2.drawContours(v,cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0],-1,cols[n],3)
    for y in (275,350,450):
        x=np.flatnonzero(np.diff(np.r_[0,m[y],0])); print(n,y,[(int(a),int(b)) for a,b in zip(x[::2],x[1::2]) if b-a>15])
cv2.imwrite("experiments/real-necklace/skin-edge.jpg",v)
