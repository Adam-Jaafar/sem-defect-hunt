import numpy as np, cv2
def blobs(im, k=5, thr=6, minA=4, bright=True):
    m=cv2.medianBlur((np.clip(im,0,1)*255).astype(np.uint8),k).astype(np.float32)
    bg=cv2.medianBlur(m.astype(np.uint8),31).astype(np.float32)
    d=(m-bg) if bright else (bg-m)
    s=1.4826*np.median(np.abs(d-np.median(d)))+1e-3
    mask=(d>thr*s).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(mask)
    out=[]
    for i in range(1,n):
        x,y,w,h,a=st[i]
        if a<minA: continue
        out.append(dict(u=float(cen[i][0]),v=float(cen[i][1]),w=int(w),h=int(h),a=int(a),peak=float(d[lab==i].max()/s)))
    return sorted(out,key=lambda o:-o["a"]*o["peak"])
