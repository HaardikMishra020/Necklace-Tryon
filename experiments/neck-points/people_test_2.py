"""The second model on our own people. Green = real, blue = app, orange = cross-check, red = model (resting spot), chain painted out. people_test_2.py [deep|head]"""
import sys,json,cv2,numpy as np,torch; from pathlib import Path
sys.path.insert(0,"experiments/neck-points"); from neck_model_2 import Net; from neck_model import ready; torch.set_num_threads(2); K=sys.argv[1] if len(sys.argv)>1 else "deep"; net=Net(f"tryon-data/neck-points/model-2/neck-{K}.pt"); H=Path("tryon-data/neck-points/people"); R=json.loads((H/"people.json").read_text()); T={}; tiles=[]; OUT={}
def ask(v):
    o=net(torch.stack([ready(v),ready(v[:,::-1].copy())])); A=[]
    for p,s,w in o: q=p[1][::-1]*(-1,1)+(1,0); A.append(((p[0]*s[0][:,None]+q*s[1][::-1][:,None])/(s[0]+s[1][::-1])[:,None],(s[0]+s[1][::-1])/2,np.linalg.norm(p[0]-q,axis=1)*640/20.1,[net.why[i] for i in w[0]]))
    return A
for n,r in R.items():
    M=np.array(r["M"]); inside=lambda q:(np.array(q)*640+(-64,130)-M[:,2])@np.linalg.inv(M[:,:2]).T; go=lambda p:((np.array(p,float)@M[:,:2].T+M[:,2])-(-64,130))*.7; u=r["ppc"]; v=cv2.imread(str(H/(f"{n}-2-bare.png" if r["real"] else f"{n}-2.png"))); lo,hi=ask(v); m=inside(hi[0]); OUT[n]=dict(model=m.tolist(),choker=inside(lo[0]).tolist(),sure=hi[1].tolist(),apart=hi[2].tolist()); line=f"{n:12} sure {hi[1].round(2)} mirrored differs {hi[2].round(1)} {hi[3]}"
    if r["real"]:
        e=lambda p:np.linalg.norm(np.array(p)-r["real"],axis=1)/u; E={"app":e(r["app"]),"cross":e(r["check"]),"model":e(m)}; line+=" | "+" ; ".join(f"{k} {x.round(1)}" for k,x in E.items())+f" | model down(+)/up(-) {((m-r['real'])[:,1]/u).round(1)}"
        for k,x in E.items(): T.setdefault(("new" if n[0]!="w" else "older",k),[]).extend(x)
    else: line+=f" | from cross-check {(np.linalg.norm(m-r['check'],axis=1)/u).round(1)}, from app {(np.linalg.norm(m-r['app'],axis=1)/u).round(1)}"
    print(line,flush=True); w=cv2.imread(str(H/f"{n}-2.png"))
    for pts,c,z in((r["app"],(255,120,0),9),(r["check"],(0,140,255),6))+(((r["real"],(0,220,0),12),) if r["real"] else ()): [cv2.circle(w,tuple(int(a) for a in go(p)),z,c,2) for p in pts]
    for q in hi[0]: c=tuple(int(a*448) for a in q); cv2.circle(w,c,6,(255,255,255),-1); cv2.circle(w,c,4,(0,0,255),-1)
    cv2.putText(w,n,(8,20),0,.6,(255,255,255),4); cv2.putText(w,n,(8,20),0,.6,(0,0,0),1); tiles.append(w)
for (g,k),x in sorted(T.items()): print(f"{g:6}{k:6} average {np.mean(x):.2f} middle {np.median(x):.2f} worst {max(x):.1f} ({len(x)} ends)")
(H/f"model-2-{K}.json").write_text(json.dumps(OUT)); cv2.imwrite(str(H/f"sheet-2-{K}.jpg"),np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)]))
