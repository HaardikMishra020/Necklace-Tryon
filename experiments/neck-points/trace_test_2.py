"""Does the second model follow the traces of a painted-out chain? False chains are painted out in the wrong place and the answer must not move."""
import sys,json,cv2,numpy as np,torch; from pathlib import Path
sys.path.insert(0,"experiments/neck-points"); from neck_model_2 import Net; from neck_model import ready; torch.set_num_threads(2); net=Net(); H=Path("tryon-data/neck-points/people"); R=json.loads((H/"people.json").read_text()); C=20.1*.7
def ask(v):
    (p,s,_),=net(torch.stack([ready(v),ready(v[:,::-1].copy())]),(6.,)); q=p[1][::-1]*(-1,1)+(1,0); return ((p[0]*s[0][:,None]+q*s[1][::-1][:,None])/(s[0]+s[1][::-1])[:,None])*448
def paint(v,ends,drop=9):
    a,b=ends; t=np.linspace(0,1,40)[:,None]; c=a+(b-a)*t; c[:,1]+=(4*t*(1-t))[:,0]*drop*C; h=np.zeros(v.shape[:2],np.uint8); cv2.polylines(h,[np.int32(c)],False,255,int(1.0*C)); return cv2.inpaint(v,h,5,cv2.INPAINT_TELEA)
W={"new":[],"older":[]}; A=[]; X=[]
for n,r in R.items():                      # the real chain and two false ones, all false ones on one side
    if not r["real"]: continue
    M=np.array(r["M"]); go=lambda p:((np.array(p,float)@M[:,:2].T+M[:,2])-(-64,130))*.7; g=go(r["real"]); v=cv2.imread(str(H/f"{n}-2-bare.png"))
    for s in(-1,1):
        e=np.linalg.norm(ask(paint(paint(v,g+(0,1.7*s*C)),g+(0,3.4*s*C)))-g,axis=1)/C; W["older" if n[0]=="w" else "new"]+=list(e)
    A+=list(np.linalg.norm(np.array(r["app"])-r["real"],axis=1)/r["ppc"]); X+=list(np.linalg.norm(np.array(r["check"])-r["real"],axis=1)/r["ppc"])
for k,e in W.items(): print(f"false chains on one side only, {k} people: average {np.mean(e):.2f}, middle {np.median(e):.2f}, worst {max(e):.1f} ({len(e)})")
e=W["new"]+W["older"]; print(f"all 8 people: model {np.mean(e):.2f} | app {np.mean(A):.2f} | cross-check {np.mean(X):.2f}")
