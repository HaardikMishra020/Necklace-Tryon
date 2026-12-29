# restore product detail on R18-20 and measure it against the composite Klein was given
import cv2,sys,numpy as np
from pathlib import Path
O=Path(sys.argv[1]); f=np.float32; B=lambda m,s:cv2.GaussianBlur(m,(0,0),s)
g=cv2.imread('next-try/5-composite-guide.jpg').astype(f); bare=cv2.imread('data/images/2aa125a4fb10.jpg').astype(f)
hsv=cv2.cvtColor(g.astype(np.uint8),cv2.COLOR_BGR2HSV); df=np.abs(g-bare).max(2)
m=((df>30)&(hsv[...,1]>90)&(hsv[...,0]<32)).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9)))
core=cv2.erode(m,np.ones((7,7)))>0; al=B(cv2.erode(m,np.ones((3,3))).astype(f),1.2)[...,None]
G=lambda im:cv2.cvtColor(im.astype(f),cv2.COLOR_BGR2GRAY)
hf=lambda im,s=2.0:(G(im)-B(G(im),s))[core]
def score(im): return np.corrcoef(hf(im),hf(g))[0,1], hf(im).std()/hf(g).std()
for n,p in((18,'cf9aa256c4d4'),(19,'e3c255342edf'),(20,'de4138cb1f68')):
    r=cv2.resize(cv2.imread(f'data/images/{p}.png'),(1332,1332),interpolation=cv2.INTER_CUBIC).astype(f)
    w=np.eye(2,3,dtype=f)
    _,w=cv2.findTransformECC(G(g),G(r),w,cv2.MOTION_AFFINE,(3,60,1e-5),None,5)
    ra=cv2.warpAffine(r,w,(1332,1332),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    print(f'R{n} shift px',np.round(w[:,2],2),'detail match/strength before %.3f %.2f'%score(ra),end='')
    for s in (3,8,20):
        x=np.clip(ra*(1-al)+(g-B(g,s)+B(ra,s))*al,0,255); print(f' | restored s={s}: %.3f %.2f'%score(x),end='')
        if n==18 and s==8: cv2.imwrite(str(O/'C.png'),x.astype(np.uint8))
    print()
