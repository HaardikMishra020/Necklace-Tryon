import json,sys
sys.path.insert(0,"tryon")
import numpy as np, place_necklace as pl
from pathlib import Path
M={"p2":370+430,"p3":828+1778,"p4":394+606,"p5":834+268,"p6":129+287,"p7":480*.888+1431}; info=json.loads(Path("tryon-data/necklaces/pendant-wood/necklace.json").read_text()); T={}
for n,m in M.items():
    for w,f,p in (("app",f"experiments/neck-ends/app/{n}",.9),("new",f"experiments/corner/read/{n}",.3)):
        pl.PAST_CM=p; d=json.loads(Path(f+"/person.json").read_text()); c=pl.place(info,d,38.0)[1]; x=float(np.median(c[c[:,1]>c[:,1].max()-1][:,0])); e=(x+d["crop_at"][0]-m)/d["px_per_cm"]; T.setdefault(w,[]).append(abs(e)); print(n,w,f"{e:+.1f}",end="  ")
print({w:round(float(np.mean(v)),2) for w,v in T.items()})
