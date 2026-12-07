import sys, numpy as np, soundfile as sf
x,sr=sf.read(sys.argv[1],dtype='float32',always_2d=True); x=x.mean(1)
h=int(sr*0.05); n=len(x)//h
e=np.sqrt((x[:n*h].reshape(n,h)**2).mean(1)); db=20*np.log10(e+1e-6)
thr=np.percentile(db,90)-18
on=db>thr
# smooth: fill gaps <0.35s
segs=[];i=0
while i<n:
    if on[i]:
        j=i
        while j<n and (on[j] or on[j:j+7].any()): j+=1
        if (j-i)*0.05>0.3: segs.append((i*0.05,j*0.05))
        i=j
    else: i+=1
a,b=float(sys.argv[2]),float(sys.argv[3])
for s,t in segs:
    if t>a and s<b: print(f"{s:7.2f}-{t:7.2f} ({t-s:4.1f})")
