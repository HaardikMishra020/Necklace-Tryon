"""Prompt B result + the product's fine detail, with the leftover bits at the right hair tip put back to the original photo."""
import cv2,glob,numpy as np
D='composite/output/klein-prompts/'; f=np.float32; B=lambda m,s:cv2.GaussianBlur(m,(0,0),s); G=lambda i:cv2.cvtColor(np.clip(i,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(f); H=1332
comp=cv2.imread('next-try/11-new-composite.png').astype(f); bare=cv2.imread('data/images/2aa125a4fb10.jpg').astype(f); vis=cv2.imread('composite/output/compositing-test/new-composite-mask.png',0).astype(f)/255
r=cv2.resize(cv2.imread(glob.glob(D+'prompt_B_colour_seed1_*.png')[0]),(H,H),interpolation=cv2.INTER_CUBIC).astype(f)
w=np.eye(2,3,dtype=f); _,w=cv2.findTransformECC(G(comp),G(r),w,cv2.MOTION_AFFINE,(3,80,1e-5),None,5)
r=cv2.warpAffine(r,w,(H,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
core=cv2.erode((vis>.98).astype(np.uint8),np.ones((9,9)))>0; hf=lambda i,s:(G(i)-B(G(i),s))[core]
gain=hf(r,8).std()/hf(comp,8).std(); print('detail gain %.2f'%gain)   # the composite's contrast was toned down; bring it to B's level
x=r*(1-vis[...,None])+((comp-B(comp,8))*gain+B(r,8))*vis[...,None]
tidy=np.zeros((H,H),f); cv2.ellipse(tidy,(1088,358),(24,24),0,0,360,1,-1); tidy=B(tidy,2.5)[...,None]
x=np.clip(x*(1-tidy)+bare*tidy,0,255); print('detail match before %.3f after %.3f'%(np.corrcoef(hf(comp,2),hf(r,2))[0,1],np.corrcoef(hf(comp,2),hf(x,2))[0,1]))
cv2.imwrite(D+'restored_B.png',x.astype(np.uint8))
