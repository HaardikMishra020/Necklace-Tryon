import cv2,numpy as np
H='experiments/corner/'; b=np.full((520,1040,3),255,np.uint8)
for name,g in (('worn-people',['w5','w6','w7','w8','w2','w10']),('seven',['p1','p2','p3','p4','p5','p6','p7'])):
    t=[cv2.imread(H+n+'-pendant-wood.jpg') for n in g]; t+=[b]*(len(t)%2); cv2.imwrite(H+name+'.jpg',np.vstack([np.hstack([t[i],np.full((520,14,3),255,np.uint8),t[i+1]]) for i in range(0,len(t),2)]))
