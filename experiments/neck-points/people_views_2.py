"""The wider view (32 cm, neck and shoulders) of our 20 people for the second model; also with the real chain painted out."""
import sys,json,cv2,numpy as np; from pathlib import Path
sys.path.insert(0,"tryon"); import prepare_necklace as pn; H=Path("tryon-data/neck-points/people"); R=json.loads((H/"people.json").read_text()); s=Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(s[s.index("REAL = "):s.index("def fitted")]); s=Path("experiments/neck-points/people_views.py").read_text(encoding="utf-8"); exec(s[s.index("NEW={"):s.index("def frame")]); exec(s[s.index("L=[]"):s.index("R={}")])
for n,ph in L:
    im=pn.load(ph)[...,:3]; r=R[n]; M=np.array(r["M"]); W=M.copy(); W[:,2]-=(-64,130); W*=.7; f=cv2.INTER_AREA if np.hypot(*W[:,0])<1 else cv2.INTER_CUBIC; v=cv2.warpAffine(im,W,(448,448),flags=f,borderMode=cv2.BORDER_REPLICATE); cv2.imwrite(str(H/f"{n}-2.png"),v)
    if n in REAL or n in NEW:
        real=np.array(NEW[n],float) if n in NEW else None
        if real is None: q=json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); real=np.array(REAL[n],float)*q["crop_px"]/800+q["crop_at"]
        h=np.zeros(im.shape[:2],np.uint8); cv2.polylines(h,[np.int32(real)],False,255,max(3,int(1.3*r["ppc"]))); h=cv2.warpAffine(h,W,(448,448)); cv2.imwrite(str(H/f"{n}-2-bare.png"),cv2.inpaint(v,(h>100).astype(np.uint8),5,cv2.INPAINT_TELEA))
print(len(L),"views")
