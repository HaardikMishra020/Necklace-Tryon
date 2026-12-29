import cv2,sys,numpy as np
S=sys.argv[1]; f=np.float32; B=lambda m,s:cv2.GaussianBlur(m,(0,0),s); G=lambda i:cv2.cvtColor(np.clip(i,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(f)
comp=cv2.imread('next-try/11-new-composite.png').astype(f); bare=cv2.imread('data/images/2aa125a4fb10.jpg').astype(f); vis=cv2.imread('composite/output/compositing-test/new-composite-mask.png',0).astype(f)/255
H=1332; core=cv2.erode((vis>.98).astype(np.uint8),np.ones((9,9)))>0; al=np.clip(vis,0,1)[...,None]
hf=lambda i:(G(i)-B(G(i),2))[core]
far=cv2.dilate((vis>.02).astype(np.uint8),np.ones((121,121)))==0
def gold(n,m):
    l=cv2.cvtColor(np.clip(m/255,0,1).astype(f),cv2.COLOR_BGR2LAB)[core]; print('  gold',n,'bright %.0f contrast %.1f p95 %.0f colour %.0f'%(l[:,0].mean(),l[:,0].std(),np.percentile(l[:,0],95),np.hypot(l[:,1],l[:,2]).mean()))
gold('composite',comp)
out={}
def dark(m):
    q=B(G(m),1.5)/np.maximum(B(G(bare),1.5),1); hsv=cv2.cvtColor(bare.astype(np.uint8),cv2.COLOR_BGR2HSV); sk=((hsv[...,0]<25)|(hsv[...,0]>165))&(G(bare)>90)
    near=(cv2.dilate((vis>.02).astype(np.uint8),np.ones((41,41)))>0)&(cv2.dilate((vis>.02).astype(np.uint8),np.ones((5,5)))==0)&sk; ring=(cv2.dilate((vis>.02).astype(np.uint8),np.ones((181,181)))>0)&(cv2.dilate((vis>.02).astype(np.uint8),np.ones((101,101)))==0)&sk
    return 1-q[near].mean()/q[ring].mean()
print('  shadow strength near necklace: composite %.3f'%dark(comp))
for s in (1,2,3):
    r=cv2.resize(cv2.imread(f'{S}/finish_p1_wide_seed{s}_00001_.png'),(H,H),interpolation=cv2.INTER_CUBIC).astype(f)
    w=np.eye(2,3,dtype=f); _,w=cv2.findTransformECC(G(comp),G(r),w,cv2.MOTION_AFFINE,(3,60,1e-5),None,5)
    ra=cv2.warpAffine(r,w,(H,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    print(f'seed{s} shift',np.round(w[:,2],2),'detail %.3f'%np.corrcoef(hf(comp),hf(ra))[0,1],'shadow %.3f'%dark(ra),'far change %.1f'%np.abs(ra-bare).mean(2)[far].mean(),'skin L shift %.1f'%(G(ra)-G(bare))[far].mean()); gold(f'seed{s}',ra)
    x=ra*(1-al)+(comp-B(comp,8)+B(ra,8))*al; x=np.clip(x,0,255); out[s]=(ra,x); print('   restored detail %.3f'%np.corrcoef(hf(comp),hf(x))[0,1]); gold('restored',x)
    cv2.imwrite(f'{S}/restored_seed{s}.png',x.astype(np.uint8))
r11=cv2.resize(cv2.imread('data/images/cff83d39255f.png'),(H,H),interpolation=cv2.INTER_CUBIC)
I=[('composite in',comp),('seed 1',out[1][0]),('seed 2',out[2][0]),('seed 3',out[3][0]),('seed 1 + detail',out[1][1]),('R11 Klein alone',r11)]
I=[(n,np.clip(m,0,255).astype(np.uint8)) for n,m in I]
v=[cv2.putText(cv2.resize(m[150:1010,150:1250],(780,610),interpolation=cv2.INTER_AREA),n,(12,35),0,1,(0,0,255),2) for n,m in I]
cv2.imwrite(S+'/full.jpg',np.vstack([np.hstack(v[:3]),np.hstack(v[3:])]))
z=lambda m,x,y,s=300:cv2.resize(m[y:y+s,x:x+s],(460,460),interpolation=cv2.INTER_CUBIC)
cv2.imwrite(S+'/zoom.jpg',np.vstack([np.hstack([z(m,x,y) for _,m in I[:5]]) for x,y in((200,200),(950,250),(520,690))]))
