import sys, math, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"/tmp")
from psize_benchmark import ALGS, crop_particle
from PIL import Image
p=0.127/3191.0/1024; REF=9.976
print("alg".ljust(16),"frame0  frame1  frame2   mean_um  dev_vs_accepted_%  repeat_sd_%")
for k,f in ALGS.items():
    v=[]
    for i in range(3):
        im=np.asarray(Image.open(f"/tmp/p/ps3_{i}.png")).astype(np.float32)/255
        try: v.append(f(crop_particle(im))*p*1e6)
        except Exception: v.append(float("nan"))
    v=np.array(v); m=np.nanmean(v)
    print(k.ljust(16)," ".join(f"{x:7.3f}" for x in v),f"{m:9.3f}",f"{100*(m-REF)/REF:15.2f}",f"{100*np.nanstd(v,ddof=1)/m:12.2f}")
