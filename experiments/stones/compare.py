"""python compare.py OUT.jpg RESULT_FOLDER_A RESULT_FOLDER_B [x0 y0 x1 y1 as shares]: same area of both, side by side"""
import cv2,sys,numpy as np,json
T=[]; box=None; z=[float(v) for v in sys.argv[4:8]] or [0,0,1,1]
for d in sys.argv[2:4]:
    r=cv2.imread(d+"/result.png"); m=cv2.imread(d+"/mask.png",0); ys,xs=np.nonzero(m>100)
    if box is None: x,y,w,h=xs.min()-40,ys.min()-40,np.ptp(xs)+80,np.ptp(ys)+80; box=[max(int(v),0) for v in(x+z[0]*w,y+z[1]*h,x+z[2]*w,y+z[3]*h)]
    r=r[box[1]:box[3],box[0]:box[2]]; k=min(1000/r.shape[0],900/r.shape[1]); T.append(cv2.resize(r,None,fx=k,fy=k,interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC)); j=json.load(open(d+"/report.json")); print(j.get("stones"),j.get("stones_at_the_edge"))
cv2.imwrite(sys.argv[1],np.hstack(T))
