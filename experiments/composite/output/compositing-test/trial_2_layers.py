import cv2,sys,numpy as np
from pathlib import Path
O=Path(sys.argv[1]); f=np.float32
d=np.load(O/'layers.npz'); bare=d['bare'].astype(f); c,a=d['c1'],d['a1']; H,W=a.shape
B=lambda m,s:cv2.GaussianBlur(m.astype(f),(0,0),s)
Y,X=np.mgrid[:H,:W]
L=cv2.cvtColor(bare.astype(np.uint8),cv2.COLOR_BGR2GRAY)
# hair in front: solid dark mass + thin dark strands, only in the two hair areas
bh=cv2.morphologyEx(L,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))).astype(f)
local=cv2.morphologyEx(L,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))).astype(f)
strand=np.clip((bh/np.maximum(local,1)-0.10)/0.30,0,1)
mass=np.clip((62-B(L,2))/14,0,1)
hsv=cv2.cvtColor(bare.astype(np.uint8),cv2.COLOR_BGR2HSV)
area=np.zeros((H,W),np.uint8)
cv2.fillPoly(area,[np.array([[200,0],[520,0],[500,360],[270,370]])],1); cv2.fillPoly(area,[np.array([[1020,0],[1332,0],[1332,330],[1130,420],[1040,400],[1034,240]])],1)
mass=np.where(X>900,np.clip((78-B(L,2.5))/16,0,1),mass)*(1-np.clip((Y-385)/20.0,0,1))
mass=np.where((X>900)&((hsv[...,0]>90)&(hsv[...,0]<115)&(hsv[...,1]>90)),0,mass).astype(f)
mass=np.where((X>900)&((X<1050)|(Y>375)),0,mass).astype(f)
hair=np.maximum(strand*0.9,B(mass,0.8))*B(area,5)
# neck in front of the far end: above this line the necklace has gone round the neck
front=np.zeros((H,W),f); cv2.fillPoly(front,[np.array([[900,0],[1006,240],[1024,300],[1046,340],[1040,352],[1000,352],[900,352]])],1.0); front=B(front,1.2)
vis=a*(1-hair)*(1-front)
n,l,st,_=cv2.connectedComponentsWithStats((vis>0.5).astype(np.uint8)); keep=(l==1+st[1:,4].argmax()).astype(np.uint8); print('dropped islands px',int(((vis>0.5)&(keep==0)).sum())); vis=vis*B(cv2.dilate(keep,np.ones((5,5))),0.8)
# tone: softer contrast, less orange, then follow scene light
lab=cv2.cvtColor((np.clip(c,0,255)/255).astype(f),cv2.COLOR_BGR2LAB); m=a>0.6
ref=cv2.imread(str(Path(sys.argv[2])/'data/images/cff83d39255f.png')); rl=cv2.cvtColor((ref/255).astype(f),cv2.COLOR_BGR2LAB); rh=cv2.cvtColor(ref,cv2.COLOR_BGR2HSV)
rm=(rh[...,0]>8)&(rh[...,0]<30)&(rh[...,1]>120)&(np.mgrid[:1024,:1024][0]>250)&(np.mgrid[:1024,:1024][0]<720)
print('composite gold mean/std',lab[m].mean(0),lab[m].std(0)); print('Klein gold     mean/std',rl[rm].mean(0),rl[rm].std(0))
t=0.35; out=lab.copy()
for i in range(3):
    mu,sd=lab[m][:,i].mean(),lab[m][:,i].std(); g=1 if i else rl[rm][:,i].std()/sd
    out[...,i]=lab[...,i]*(1-t)+((lab[...,i]-mu)*g+rl[rm][:,i].mean())*t
col=cv2.cvtColor(out,cv2.COLOR_LAB2BGR)*255
sk=B(L,45); light=np.clip((sk/np.median(sk[m]))**0.8,0.62,1.1); col=np.clip(col*light[...,None],0,255)
# match the photo's softness, then its grain
col=B(col,0.45); 
flat=bare[560:660,560:760]; g=(flat-B(flat,2)).std(); print('photo grain',g); col+=np.random.default_rng(0).normal(0,g,(H,W,1))
# shadows, light from upper left: tight contact + cast to lower right + wide occlusion
sh=lambda dx,dy,s:B(cv2.warpAffine(vis,f([[1,0,dx],[0,1,dy]]),(W,H)),s)
S=1-(1-0.62*sh(3,4,2.2))*(1-0.42*sh(9,11,6))*(1-0.16*sh(12,18,24))
skin=np.clip((hsv[...,0]<25)|(hsv[...,0]>165),0,1).astype(f); S*=B(skin,2)*(1-hair)*(1-front)
under=bare*np.power(np.clip(1-S,0,1)[...,None],f([1.25,1.08,0.85]))
res=under*(1-vis[...,None])+col*vis[...,None]
cv2.imwrite(str(O/'F.png'),np.clip(res,0,255).astype(np.uint8)); cv2.imwrite(str(O/'F-mask.png'),(vis*255).astype(np.uint8))
G=lambda i:cv2.cvtColor(np.clip(i,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(f)
k=cv2.erode((vis>0.98).astype(np.uint8),np.ones((9,9)))>0; h=lambda i:(G(i)-B(G(i),2))[k]
print('detail match %.3f strength %.2f'%(np.corrcoef(h(d['c1']),h(res))[0,1],h(res).std()/h(d['c1']).std()))
