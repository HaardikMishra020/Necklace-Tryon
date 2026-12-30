"""When is the second model wrong? Unseen photos of both sets, each looked at twice (as it is and mirrored): how sure it is and how far the two answers lie apart, against the real miss."""
import sys,json; sys.path.insert(0,"experiments/neck-points"); t=open("experiments/neck-points/cell_2b_train.py",encoding="utf-8").read(); exec(t[:t.index("began = time.time(); dice")])
from neck_model_2 import Net; from neck_model import ready; torch.set_num_threads(2); net=Net(); Q=[]
un=[r for r in rows if r["part"]=="test" and not r.get("pair")]; random.Random(5).shuffle(un); un=[r for r in un if r["set"]=="fashion"][:40]+[r for r in un if r["set"]=="portrait"][:22]
for r in un:
    im,c=load(r); v=bare((r,im,c,None,None)); M=np.array(r["M"],float); M[:,2]-=(X0,Y0); M*=.7; v=cv2.warpAffine(v,M,(448,448),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); (p,s,_),=net(torch.stack([ready(v),ready(v[:,::-1].copy())]),(6.,)); q=p[1][::-1]*(-1,1)+(1,0); a=(s[0]+s[1][::-1])/2; m=(p[0]*s[0][:,None]+q*s[1][::-1][:,None])/(2*a)[:,None]; d=np.linalg.norm(p[0]-q,axis=1)*640/CM
    for k in(0,1):
        if r["pts"][k]: g=(M[:,:2]@r["pts"][k]+M[:,2])/448; Q.append((a[k],d[k],np.linalg.norm(m[k]-g)*640/CM))
Q=np.array(Q); print(len(Q),"ends, average miss %.2f, over 2 cm %.0f%%"%(Q[:,2].mean(),100*(Q[:,2]>2).mean()))
for name,i,cuts in(("sure",0,(0,.5,.6,.7,.8,.9,1.01)),("two answers apart, cm",1,(0,.2,.5,1,1.5,3,50))):
    for lo,hi in zip(cuts,cuts[1:]):
        s=(Q[:,i]>=lo)&(Q[:,i]<hi); print(f"  {name} {lo}-{hi}: {s.sum()} ends"+(f", average miss {Q[s,2].mean():.2f}, over 2 cm {100*(Q[s,2]>2).mean():.0f}%" if s.any() else ""))
