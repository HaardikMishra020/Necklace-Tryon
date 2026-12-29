import cv2,sys,glob,numpy as np
S=sys.argv[1]; f=np.float32; B=lambda m,s:cv2.GaussianBlur(m,(0,0),s); G=lambda i:cv2.cvtColor(np.clip(i,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(f)
H=1332; rd=lambda p:cv2.resize(cv2.imread(p),(H,H),interpolation=cv2.INTER_CUBIC).astype(f)
comp=rd('next-try/11-new-composite.png'); bare=rd('data/images/2aa125a4fb10.jpg'); vis=cv2.imread('composite/output/compositing-test/new-composite-mask.png',0).astype(f)/255
core=cv2.erode((vis>.98).astype(np.uint8),np.ones((9,9)))>0; al=vis[...,None]; hf=lambda i:(G(i)-B(G(i),2))[core]
far=cv2.dilate((vis>.02).astype(np.uint8),np.ones((121,121)))==0
def stats(m):   # own mask per image, so moved necklaces and R11 are measured alike
    d=B(np.abs(m-bare).max(2),2)>30; h=cv2.cvtColor(np.clip(m,0,255).astype(np.uint8),cv2.COLOR_BGR2HSV); k=d&(h[...,0]<35)&(h[...,1]>70)
    k=cv2.erode(cv2.morphologyEx(k.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9))),np.ones((7,7)))>0; l=cv2.cvtColor(np.clip(m/255,0,1).astype(f),cv2.COLOR_BGR2LAB)[k]; ys,xs=np.nonzero(k)
    return 'bright %.0f p95 %.0f colour %.0f hue(b/a) %.1f | width %d lowest %d'%(l[:,0].mean(),np.percentile(l[:,0],95),np.hypot(l[:,1],l[:,2]).mean(),l[:,2].mean()/l[:,1].mean(),np.percentile(xs,99.8)-np.percentile(xs,.2),np.percentile(ys,99.9))
r11=rd('data/images/cff83d39255f.png'); print('composite ',stats(comp)); print('R11       ',stats(r11)); old=rd('composite/output/klein-finish/finish_p1_wide_seed1_00001_.png'); print('R97       ',stats(old))
I=[('composite in',comp),('R97 first prompt',old)]
for n in('A_light','B_colour','C_rephotograph'):
    r=rd(glob.glob(f'{S}/prompt_{n}_seed1_*.png')[0]); w=np.eye(2,3,dtype=f); _,w=cv2.findTransformECC(G(comp),G(r),w,cv2.MOTION_AFFINE,(3,80,1e-5),None,5)
    ra=cv2.warpAffine(r,w,(H,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    print(n.ljust(15),stats(r)); print('   shift',np.round(w[:,2],1),'zoom %.4f'%w[0,0],'detail match %.3f'%np.corrcoef(hf(comp),hf(ra))[0,1],'away-from-necklace change %.1f'%np.abs(ra-bare).mean(2)[far].mean())
    # local movement of the necklace, not just the frame
    fl=cv2.calcOpticalFlowFarneback(B(G(comp),1).astype(np.uint8),B(G(ra),1).astype(np.uint8),None,.5,4,41,4,7,1.5,0); mv=np.hypot(*np.moveaxis(fl,2,0))[core]; print('   necklace local movement px: median %.2f, 95%% %.2f'%(np.median(mv),np.percentile(mv,95)))
    I.append((n,r))
    cv2.imwrite(f'{S}/restored_{n}.png',np.clip(ra*(1-al)+(comp-B(comp,8)+B(ra,8))*al,0,255).astype(np.uint8))
I.append(('R11 Klein alone',r11)); I=[(n,np.clip(m,0,255).astype(np.uint8)) for n,m in I]
v=[cv2.putText(cv2.resize(m[150:1010,150:1250],(780,610),interpolation=cv2.INTER_AREA),n,(12,35),0,1,(0,0,255),2) for n,m in I]
cv2.imwrite(S+'/full.jpg',np.vstack([np.hstack(v[:3]),np.hstack(v[3:])]))
z=lambda m,x,y,s=300:cv2.resize(m[y:y+s,x:x+s],(400,400),interpolation=cv2.INTER_CUBIC)
cv2.imwrite(S+'/zoom.jpg',np.vstack([np.hstack([z(m,x,y) for _,m in I]) for x,y in((200,200),(950,250),(520,690))]))
