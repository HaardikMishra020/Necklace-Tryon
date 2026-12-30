"""Step 2 (Python with PyTorch): the trained model on our own people against the app and the cross-check. Green = real, blue = app, orange = cross-check, red = model."""
import sys,json,cv2,numpy as np,torch; from pathlib import Path
sys.path.insert(0,"experiments/neck-points"); from neck_model import Net,ready; torch.set_num_threads(2); net=Net(); H=Path("tryon-data/neck-points/people"); R=json.loads((H/"people.json").read_text()); K=.875; T={}; tiles=[]
def ask(v,shifts=(0,45,90)):
    """Three views, each lower on the body, and mirrored; averaged by how sure the model is."""
    X,at=[],[]
    for s in shifts:
        c=cv2.resize(v[s:s+512,64:448],(336,448),interpolation=cv2.INTER_AREA); X+=[ready(c),ready(c[:,::-1].copy())]; at+=[(s,0),(s,1)]
    p,sure,why=net(torch.stack(X)); Q=[]
    for (s,m),q in zip(at,p):
        q=q*(384,512); 
        if m: q=q[::-1]*(-1,1)+(384,0)
        Q.append(q+(64,s))
    sure=np.array([a[::-1] if m else a for (s,m),a in zip(at,sure)]); why=np.array([a[::-1] if m else a for (s,m),a in zip(at,why)]); Q=np.array(Q); return Q[0],(Q*sure[...,None]).sum(0)/sure.sum(0)[:,None],sure.mean(0),np.linalg.norm(Q-Q.mean(0),axis=2).mean(0)/20.1,[net.why[i] for i in why[0]]
for n,r in R.items():
    M=np.array(r["M"]); go=lambda p:np.array(p,float)@M[:,:2].T+M[:,2]; back=lambda q:(np.array(q)-M[:,2])@np.linalg.inv(M[:,:2]).T; v=cv2.imread(str(H/f"{n}.png")); one,many,sure,spread,why=ask(v); u=r["ppc"]; line=f"{n:12} sure {sure.round(2)} spread {spread.round(1)} {why}"; err={}
    if r["real"]:
        e=lambda p:np.linalg.norm(np.array(p)-r["real"],axis=1)/u; err={"app now":e(r["app"]),"cross-check":e(r["check"]),"model":e(back(many)),"model, one view":e(back(one))}; b=ask(cv2.imread(str(H/f"{n}-bare.png"))); err["model, chain painted out"]=e(back(b[1])); g="new" if not n.startswith("w") else "older"
        for k,x in err.items(): T.setdefault((g,k),[]).extend(x)
        line+=" | "+" ; ".join(f"{k} {x.round(1)}" for k,x in err.items())
    else: line+=f" | from the cross-check {(np.linalg.norm(back(many)-r['check'],axis=1)/u).round(1)}, from the app {(np.linalg.norm(back(many)-r['app'],axis=1)/u).round(1)}"
    print(line,flush=True); w=v[150:640].copy()
    for pts,c,z in ((r["app"],(255,120,0),9),(r["check"],(0,140,255),6)): [cv2.circle(w,tuple(int(a) for a in go(p)-(0,150)),z,c,3) for p in pts]
    if r["real"]: [cv2.circle(w,tuple(int(a) for a in go(p)-(0,150)),12,(0,220,0),3) for p in r["real"]]
    for q in many: c=tuple(int(a) for a in q-(0,150)); cv2.circle(w,c,7,(255,255,255),-1); cv2.circle(w,c,5,(0,0,255),-1)
    for c,z in (((255,255,255),4),((0,0,0),1)): cv2.putText(w,n,(8,24),0,.8,c,z)
    tiles.append(w)
for g in ("older","new"):
    for (h,k),x in T.items():
        if h==g: print(f"{g:6}{k:26} average {np.mean(x):.2f}  worst {max(x):.1f}  ({len(x)} ends)")
while len(tiles)%5: tiles.append(np.full_like(tiles[0],255))
cv2.imwrite(str(H/"sheet.jpg"),np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)]))
