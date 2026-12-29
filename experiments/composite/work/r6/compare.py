import cv2, numpy as np
new=cv2.resize(cv2.imread('output/r6-improved/closeup.png'),(900,900),interpolation=cv2.INTER_AREA)
old=cv2.resize(cv2.imread('../data/images/1d7acb177cba.jpg')[1900:3700,600:2400],(900,900),interpolation=cv2.INTER_AREA)
out=np.full((960,1820,3),255,np.uint8); out[60:,:900]=old; out[60:,920:]=new
for x,t in ((10,'R6: your tracing'),(930,'R7: improved placement')): cv2.putText(out,t,(x,40),0,1.1,(0,0,0),2,cv2.LINE_AA)
cv2.imwrite('output/r6-improved/compare-with-r6.png',out)
