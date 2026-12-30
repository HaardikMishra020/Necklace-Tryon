"""Fetch only the wanted photos out of the big images.zip on Google Drive, one at a time. Goes on where it stopped. fetch_parts.py [MOST]"""
import sys,json,struct,zlib,time,http.client; from pathlib import Path
H=Path("tryon-data/deepfashion"); OUT=H/"photos"; OUT.mkdir(exist_ok=True); b=(H/"images-list.bin").read_bytes(); want=set(json.loads((H/"wanted.json").read_text())); L=[]; i=b.find(b"PK\x01\x02")
while b[i:i+4]==b"PK\x01\x02":
    how,=struct.unpack("<H",b[i+10:i+12]); crc,cs=struct.unpack("<II",b[i+16:i+24]); a,x,c=struct.unpack("<HHH",b[i+28:i+34]); off,=struct.unpack("<I",b[i+42:i+46]); n=b[i+46:i+46+a].decode(); ex=b[i+46+a:i+46+a+x]; j=0
    while off==0xffffffff and j<len(ex):
        t,l=struct.unpack("<HH",ex[j:j+4])
        if t==1: off,=struct.unpack("<Q",ex[j+4+l-8:j+4+l])
        j+=4+l
    k=n.split("/")[-1][:-4]
    if k in want and not (OUT/f"{k}.jpg").exists(): L.append((off,cs,crc,how,k))
    i+=46+a+x+c
L.sort(); L=L[:int(sys.argv[1])] if len(sys.argv)>1 else L; print(len(L),"to fetch",flush=True); HOST="drive.usercontent.google.com"; C=None; t0=time.time(); tries=0; n=0
while n<len(L):
    off,cs,crc,how,k=L[n]
    try:
        C=C or http.client.HTTPSConnection(HOST,timeout=30); C.request("GET","/download?id=1U2PljA7NE57jcSSzPs21ZurdIPXdYZtN&export=download&confirm=t",headers={"Range":f"bytes={off}-{off+cs+600}"}); r=C.getresponse()
        if r.status!=206 or "html" in r.headers.get("Content-Type",""): print("REFUSED",r.status,"after",n); sys.exit(3)
        d=r.read(); a,x=struct.unpack("<HH",d[26:30]); assert d[:4]==b"PK\x03\x04"; p=d[30+a+x:30+a+x+cs]; p=zlib.decompress(p,-15) if how==8 else p
        assert zlib.crc32(p)==crc; q=OUT/"now.part"; q.write_bytes(p); q.replace(OUT/f"{k}.jpg"); n+=1; tries=0
        if n%250==0: print(n,"of",len(L),f"{time.time()-t0:.0f} s",flush=True)
    except (OSError,http.client.HTTPException) as e:
        C=None; tries+=1
        if tries>8: print("STOPPED after",n,e); sys.exit(4)
        time.sleep(3*tries)
print("ALL DONE",n,f"{time.time()-t0:.0f} s")
