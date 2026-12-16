import numpy as np, cv2
def big_object(im, sigma=6, bright=True):
    m=cv2.medianBlur((np.clip(im,0,1)*255).astype(np.uint8),5)
    # remove horizontal line noise: subtract row medians
    f=m.astype(np.float32); f=f-np.median(f,axis=1,keepdims=True)+np.median(f)
    g=cv2.GaussianBlur(f,(0,0),sigma); g=cv2.normalize(g,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    if not bright: g=255-g
    t,_=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask=(g>t).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(mask)
    if n<2: return None
    i=1+int(np.argmax(st[1:,4])); x,y,w,h,a=st[i]
    cnt=cv2.findContours((lab==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0]
    (cx,cy),r=cv2.minEnclosingCircle(cnt)
    return dict(u=float(cen[i][0]),v=float(cen[i][1]),w=int(w),h=int(h),a=int(a),deq=2*np.sqrt(a/np.pi),rmin=float(r),touches=bool(x==0 or y==0 or x+w>=im.shape[1] or y+h>=im.shape[0]))
