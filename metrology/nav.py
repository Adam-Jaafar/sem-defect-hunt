from align import *
from blobs import blobs
def goto_px(x,u,v,ro,W=1024,H=768):
    c=x.get(); p=ro["hfw"]/W
    nx=c["stageX"]-(u-W/2)*p; ny=c["stageY"]-(v-H/2)*p
    x.set(stageX=float(nx),stageY=float(ny)); return nx,ny
def refine(x,mags,tag,pick=None,focus_span=None):
    """zoom in steps; at each: focus, pick blob nearest centre, recentre"""
    for mag in mags:
        x.set(mag=mag); im,ro=grab(x,settle=0.6)
        fs=focus_span or max(2e-6, 0.06/mag)
        focus_scan(x,fs,7); autocb(x)
        im,ro=grab(x,f"/w/{tag}_m{mag}.png",settle=0.6)
        H,W=im.shape; bs=(pick or blobs)(im)
        if not bs: print("no blob at",mag); continue
        b=min(bs[:8],key=lambda b:math.hypot(b["u"]-W/2,b["v"]-H/2)/ (1+b["a"])**0.5)
        print(mag,b); goto_px(x,b["u"],b["v"],ro,W,H)
    im,ro=grab(x,f"/w/{tag}_final.png",settle=0.6); c=x.get()
    return c["stageX"],c["stageY"],im,ro
