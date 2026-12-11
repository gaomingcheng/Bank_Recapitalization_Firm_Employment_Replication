"""Generate the two paper figures and the appendix's transmission diagram."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build(results,out):
    out.mkdir(parents=True,exist_ok=True)
    mods={a['id']:a for a in json.loads((results/'estimates.json').read_text())['models']}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'ps.fonttype':42,'axes.spines.top':False})
    blue,red='#14566D','#A55034'
    def save(fig,name):
        for ext in ('eps','png'):
            fig.savefig(out/f'{name}.{ext}',facecolor='white',dpi=500,bbox_inches='tight')
        plt.close(fig)
    e=pd.read_csv(results/'events.csv')
    f,a=plt.subplots(figsize=(6.45,3.45),layout='constrained')
    z=e[e.id.eq('main')].set_index('event').sort_index()
    a.errorbar(z.index, z.estimate,
               yerr=[z.estimate-z.ci_low, z.ci_high-z.estimate],
               fmt='o', ms=4.8, lw=1.2, color=blue, capsize=3)
    a.scatter([-1], [0], s=25, facecolors='white', edgecolors=blue, zorder=4)
    a.axhline(0,color='#516168',lw=.8)
    a.axvline(-.5,color='#7B8E92',lw=.8,ls=':')
    a.set(xticks=np.arange(-4,3),xlabel='Years from first city exposure',
          ylabel='Effect on log employment')
    a.grid(axis='y',color='#DEE7EA')
    a.set_axisbelow(True)
    save(f,'Fig1')

    p=pd.read_csv(results/'placebo.csv').estimate
    f,a=plt.subplots(figsize=(6.45,3.45),layout='constrained')
    a.hist(p,bins=28,color='#CBDDE3',edgecolor=blue,lw=.6)
    a.axvline(mods['fe']['estimate'],ls='--',color=red,lw=1.5,label='Observed assignment')
    a.axvline(0,color='#58666D',lw=.8)
    a.set(xlabel='Coefficient under permuted city assignments',ylabel='Draws')
    a.grid(axis='y',color='#DEE7EA');a.set_axisbelow(True);a.legend(frameon=False,loc='upper right')
    save(f,'Fig2')

    f,a=plt.subplots(figsize=(7.35,2.28),layout='constrained')
    a.axis('off')
    nodes=['Special-purpose\nbonds','Bank capital\nsupport','Local bank\ncredit','Firm cash\npayroll','Employment\nadjustment']
    positions=np.linspace(.082,.918,len(nodes))
    for index,(x,name) in enumerate(zip(positions,nodes)):
        a.text(x,.61,name,ha='center',va='center',transform=a.transAxes,
               bbox=dict(boxstyle='round,pad=.56',facecolor='#E8F1F4',edgecolor=blue),
               color='#183F4C',fontsize=9.3,linespacing=1.3)
        if index < len(nodes)-1:
            a.annotate('',(positions[index+1]-.081,.61),(x+.081,.61),xycoords='axes fraction',
                       arrowprops=dict(arrowstyle='->',color='#5B717A',lw=1))
    a.text(.299,.19,'Recipient-bank outcomes',transform=a.transAxes,
           ha='center',va='center',fontsize=8.8,color='#314750')
    a.text(.794,.19,'Outcomes in exposed firms',transform=a.transAxes,
           ha='center',va='center',fontsize=8.8,color='#314750')
    save(f,'FigA1')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    build(args.results,args.output)
