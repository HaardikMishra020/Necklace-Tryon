import cv2, numpy as np
c=cv2.imread('output/r8-fixed/closeup.png'); cv2.imwrite('work/r8/try.png',cv2.resize(c,(900,900),interpolation=cv2.INTER_AREA))
x=cv2.imread('output/r8-fixed/cutout.png',-1); a=x[:,:,3:]/255.0
v=(x[:,:,:3]*a+np.array([255,0,255])*(1-a)).astype(np.uint8); cv2.imwrite('work/r8/cutout.jpg',cv2.resize(v,(674,900),interpolation=cv2.INTER_AREA))
