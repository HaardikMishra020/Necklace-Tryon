"""Does the second model follow the traces of a painted-out chain? False chains are painted out in the wrong place and the answer must not move."""
import sys,json,cv2,numpy as np,torch; from pathlib import Path
sys.path.insert(0,"experiments/neck-points"); from neck_model_2 import Net; from neck_model import ready; torch.set_num_threads(2); net=Net(); H=Path("tryon-data/neck-points/people"); R=json.loads((H/"people.json").read_text()); C=20.1*.7
def ask(v):
    (p,s,_),=net(torch.stack([ready(v),ready(v[:,::-1].copy())]),(6.,)); q=p[1][::-1]*(-1,1)+(1,0); return ((p[0]*s[0][:,None]+q*s[1][::-1][:,None])/(s[0]+s[1][::-1])[:,None])*448
def paint(v,ends,drop=9):
    a,b=ends; t=np.linspace(0,1,40)[:,None]; c=a+(b-a)*t; c[:,1]+=(4*t*(1-t))[:,0]*drop*C; h=np.zeros(v.shape[:2],np.uint8); cv2.polylines(h,[np.int32(c)],False,255,int(1.0*C)); return cv2.inpaint(v,h,5,cv2.INPAINT_TELEA)
F=[];E0=[];E1=[];E2=[]
for n,r in R.items():
    M=np.array(r["M"]); go=lambda p:((np.array(p,float)@M[:,:2].T+M[:,2])-(-64,130))*.7
    if r["real"]:
        g=go(r["real"]); v=cv2.imread(str(H/f"{n}-2-bare.png")); e=np.linalg.norm(ask(v)-g,axis=1)/C; E0+=list(e)
        E1+=list(np.linalg.norm(ask(cv2.imread(str(H/f"{n}-2.png")))-g,axis=1)/C)                      # chain left in the photo
        E2+=list(np.linalg.norm(ask(paint(paint(v,g+(0,-2*C)),g+(0,2*C)))-g,axis=1)/C)                  # false chains 2 cm above and below the real one
    else:
        v=cv2.imread(str(H/f"{n}-2.png")); p=ask(v)
        for d in(-2,2): F+=list((ask(paint(v,p+(0,d*C)))-p)[:,1]/C*np.sign(d))
F=np.array(F); print(f"people without a chain, false chain 2 cm off: the answer follows it by {np.median(F):+.2f} cm (middle), {F.mean():+.2f} on average, {100*(F>1).mean():.0f}% of the ends by more than 1 cm ({len(F)})")
for n,e in(("chain painted out",E0),("chain painted out, false ones above and below too",E2),("chain left in the photo",E1)): print(f"real chains, {n}: average {np.mean(e):.2f}, worst {max(e):.1f} ({len(e)} ends)")
