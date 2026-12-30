"""Why were the choker spot and the resting spot the same? Unseen photos: tell the model the true and a false length."""
import sys,json; sys.path.insert(0,"experiments/neck-points"); t=open("experiments/neck-points/cell_2b_train.py",encoding="utf-8").read(); exec(t[:t.index("def load(r):")])
from neck_model_2 import Net; from neck_model import ready; torch.set_num_threads(2); net=Net(); n=lambda f:sum(map(f,rows)); fa=[r for r in rows if r["set"]=="fashion"]; ch=lambda r:r["drop"] is not None and r["drop"]<3
print("fashion rows to learn from: chokers",sum(ch(r) and r["part"]=="learn" for r in fa),"| all lengths",sum(r["part"]=="learn" for r in fa),"| one neck with two chains, photos",len({r["id"] for r in fa if r.get("pair") and r["part"]=="learn"}))
exec(t[t.index("def load(r):"):t.index("began = time.time(); dice")]); un=[r for r in fa if r["part"]!="learn"]; random.Random(2).shuffle(un); A=[r for r in un if ch(r)][:30]; B=[r for r in un if r["drop"] and r["drop"]>8 and not r.get("pair")][:30]; dice=random.Random(4); others=[load(r)[1] for r in fa[:200:8]]
def run(R,clean):
    E=[];D=[]
    for r in R:
        im,c=load(r); v=bare((r,im,c,dice.choice(others),(dice.uniform(-.09,.09),dice.uniform(-.09,.05)))); M=np.array(r["M"],float); M[:,2]-=(X0,Y0); M*=.7; o=net(ready(cv2.warpAffine(v,M,(448,448),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))[None],(2.,6.)); D.append((o[1][0][0]-o[0][0][0])[:,1]*640/CM)
        for s in(0,1):
            if r["pts"][s]: g=(M[:,:2]@r["pts"][s]+M[:,2])/448; E.append([np.linalg.norm(q[0][0][s]-g)*640/CM for q in o])
    return np.array(E),np.concatenate(D)
for name,R in(("people wearing a choker",A),("people wearing a long chain",B)):
    E,D=run(R,0); print(f"{name} ({len(R)} photos, {len(E)} ends): told choker {np.median(E[:,0]):.2f} cm off (average {E[:,0].mean():.2f}), told long {np.median(E[:,1]):.2f} ({E[:,1].mean():.2f}); long spot lower by {np.median(D):+.2f}")
Q=[r for r in fa if r.get("pair")]; ids=sorted({r["id"] for r in Q}); L=[]
for i in ids:
    a,b=sorted([r for r in Q if r["id"]==i],key=lambda r:r["drop"]); im,c=load(a); M=np.array(a["M"],float); s=np.hypot(*M[:,0]); v=bare((a,im,c,None,(0,0))); W=M.copy(); W[:,2]-=(X0,Y0); W*=.7; o=net(ready(cv2.warpAffine(v,W,(448,448),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))[None],(2.,6.))
    for k in(0,1):
        if a["pts"][k] and b["pts"][k]: L.append(((M@(*b["pts"][k],1)-M@(*a["pts"][k],1))[1]/CM,(o[1][0][0][k]-o[0][0][0][k])[1]*640/CM,a["part"]=="learn"))
L=np.array(L); print(f"one neck, two chains ({len(L)} sides, {int(L[:,2].sum())} of them practised on): really lower by {np.median(L[:,0]):.1f} cm, the model says {np.median(L[:,1]):+.2f}")
