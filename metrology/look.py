import sys,os; sys.path.insert(0,'/w'); os.chdir('/w')
from agent import *
cid=sys.argv[1]; x=Sess(open(f"/w/run_{cid}.sid").read().strip())
# args: u v (overview pixel @ known stage sx sy hfw)  mag  tag
u,v,sx,sy,hfw,mag,tag=map(float,sys.argv[2:9])
p=hfw/1024; x.set(stageX=sx-(u-512)*p, stageY=sy-(v-384)*p, mag=mag)
im,ro=grab(x,f"/w/{sys.argv[9]}.png",settle=1.2); c=x.get(); print(c["stageX"],c["stageY"],ro["hfw"])
