"""Numerical regions used in the directional evidence experiment."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from benchmark_alignment import ROOT, samples


def main():
    path = ROOT / "outputs" / "alignment"
    path.mkdir(parents=True, exist_ok=True)
    with (path / 'roi.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    field=dict(samples())['resist_bridge']
    ink='#162f46'
    slate='#3c596d'
    amber='#994312'
    teal='#007466'
    fig=plt.figure(figsize=(11,5.35),facecolor='white')
    fig.text(.045,.914,"Why the same resist pattern gives two different answers",fontsize=18.4,color=ink,weight='bold')
    fig.text(.045,.849,"Two 64 × 64 pixel regions on the same specimen. The only change is where we measure sharpness.",fontsize=11,color=slate)
    for x,top,code,label,clr,desc in [(.045,36,'straight','A   Straight sections',amber,'Most edges run vertically.'),(.326,107,'gap','B   Rounded ends',teal,'Edges face several directions.')]:
        fig.text(x,.755,label,color=clr,weight='bold',size=13)
        ax=fig.add_axes([x,.242,.233,.477])
        ax.imshow(field[top:top+64,79:143],cmap='gray',interpolation='nearest',vmin=.22,vmax=.78)
        ax.set_xticks([]);ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(clr); s.set_linewidth(1.5)
        fig.text(x,.177,desc,size=10.4,color=ink)
    ax=fig.add_axes([.605,.43,.33,.255])
    fig.text(.603,.755,"Detail in the weaker direction",color=ink,weight='bold',size=12)
    values=[np.median([float(r[k+'_ratio']) for r in rows]) for k in ('straight','gap')]
    ax.barh([1,0],values,color=[amber,teal],height=.43)
    ax.set_xlim(0,.226); ax.set_ylim(-.47,1.52)
    ax.set_yticks([1,0],['A','B'],color=ink,weight='bold',fontsize=11)
    ax.set_xticks([]);ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    ax.axvline(.075,ls='--',lw=1.5,color=slate)
    for y,v in zip([1,0],values):
        ax.text(v+.007,y,f'{v:.3f}',color=ink,va='center',fontsize=10.8,weight='bold')
    fig.text(.605,.367,"Dashed line = 0.075, our provisional cutoff.",fontsize=10.4,color=slate)
    fig.text(.605,.276,"A    Skip stigmator adjustment",fontsize=11.1,color=amber,weight='bold')
    fig.text(.605,.20,"B    Test X and Y, then verify",fontsize=11.1,color=teal,weight='bold')
    fig.add_artist(plt.Line2D([.045,.95],[.125,.125],lw=.75,color='#CDDADD'))
    fig.text(.045,.063,"Source: resist_bridge.png at 256 × 192. Bars show the median weak-to-strong gradient energy ratio over 15 offline trials.",color=slate,size=9.65)
    fig.savefig(path/'SEM_Directional_Detail.png',dpi=130)


if __name__ == "__main__":
    main()
