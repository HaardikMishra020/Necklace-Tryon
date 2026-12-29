import cv2, numpy as np
from pathlib import Path
E=Path("experiments/finish-test"); rows=[]
for n in ("collar","pendant-wood","pearls-white"):
    raw=cv2.imread(str(E/"placed"/n/"result.png")); m=cv2.imread(str(E/"placed"/n/"mask.png"),0); L=cv2.imread(str(E/"kaggle"/n/"light.png")); assert L.shape==raw.shape
    print(n,"light changed outside necklace:",int(np.abs(L.astype(int)-raw)[m==0].max()))
    base=cv2.resize(L,(512,512),interpolation=cv2.INTER_CUBIC).astype(int); mm=cv2.resize(m,(512,512))
    r=[raw,L]
    for s in (1,2,3):
        d=cv2.imread(str(E/"kaggle"/n/f"shadow-{s}.png")); r.append(d); g=(d.astype(int)-base).mean(2)
        print("  try",s,"outside: darker>8 %.1f%%, lighter>8 %.1f%%, mean %.1f; on necklace mean abs %.1f"%(100*(g[mm==0]<-8).mean(),100*(g[mm==0]>8).mean(),g[mm==0].mean(),np.abs(g[mm>200]).mean()))
    rows.append(np.hstack([cv2.resize(x,(480,480),interpolation=cv2.INTER_AREA) for x in r]))
cv2.imwrite(str(E/"raw-look.jpg"),np.vstack(rows))
