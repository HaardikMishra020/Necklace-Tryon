import cv2,sys,json,numpy as np
from pathlib import Path
O=Path(sys.argv[1]); ROOT=Path(sys.argv[2])
cfg=json.loads((ROOT/'composite/settings.json').read_text()); cfg['end_fade']=0; cfg['match_guide_colour']=0
cfg['side_narrow']=0.3
(O/'cfg.json').write_text(json.dumps(cfg))
sys.argv=['p',str(O/'cfg.json'),str(O/'pn')]; sys.path.insert(0,str(ROOT/'composite'))
import place_necklace as pn
from importlib import reload
f=np.float32
bare=cv2.imread(str(ROOT/'composite/inputs/portrait.jpg'))[1073:2405,555:1887]
prod=pn.read('necklace'); print(prod.shape)
old=pn.cut_out(prod)
# --- better matte: drop grey background showing between pieces, trim the fringe, bleed colour outwards
lab=cv2.cvtColor(prod,cv2.COLOR_BGR2LAB).astype(f)
bgpx=lab[cv2.dilate(old,np.ones((61,61)))==0]; bg=np.median(bgpx,0); print('bg lab',bg, 'std',bgpx.std(0))
chroma=np.hypot(lab[...,1]-bg[1],lab[...,2]-bg[2])
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
grey=cv2.morphologyEx(((chroma<14)).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
new=old.copy(); 
n,l,st,_=cv2.connectedComponentsWithStats(grey&(old>0).astype(np.uint8)); 
gap=np.isin(l,1+np.nonzero(st[1:,4]>1500)[0]); new[gap]=0
new=cv2.erode(new,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
new=cv2.GaussianBlur(new,(0,0),2.0)
core=(new>250).astype(np.uint8)
w=core.astype(f); acc=prod.astype(f)*w[...,None]
bl=cv2.GaussianBlur(acc,(0,0),6)/np.maximum(cv2.GaussianBlur(w,(0,0),6),1e-3)[...,None]
clean=np.where(core[...,None]>0,prod,np.clip(bl,0,255)).astype(np.uint8)
def lay(p,m): 
    c,a,al=pn.bend(p,m,1.0); return c.astype(f),a
c0,a0=lay(prod,old); c1,a1=lay(clean,new)
np.savez_compressed(O/'layers.npz',c0=c0,a0=a0,c1=c1,a1=a1,bare=bare)
v=[]
for c,a in((c0,a0),(c1,a1)):
    r=bare*(1-a[...,None])+c*a[...,None]; v.append(r)
z=lambda m,x,y,s=300:cv2.resize(m[y:y+s,x:x+s].astype(np.uint8),(700,700),interpolation=cv2.INTER_CUBIC)
cv2.imwrite(str(O/'matte.jpg'),np.vstack([np.hstack([z(m,x,y) for x,y in((520,690),(950,240),(200,200))]) for m in v]))
