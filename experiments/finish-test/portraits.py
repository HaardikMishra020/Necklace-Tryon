import cv2,numpy as np
from pathlib import Path
R=Path("tryon-data/results"); r=[]
for p in ("*163210*","*163228*","*163221*","*163235*"):
    i=cv2.imread(str(next(R.glob(p))/"full.jpg")); r.append(cv2.resize(i,(int(i.shape[1]*900/i.shape[0]),900),interpolation=cv2.INTER_AREA))
cv2.imwrite("experiments/finish-test/app-portraits.jpg",np.hstack(r))
