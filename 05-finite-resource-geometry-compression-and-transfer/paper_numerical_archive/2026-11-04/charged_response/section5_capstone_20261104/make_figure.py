"""Family-level capstone comparison; individual dots, not invented confidence bars."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parent
files=[ROOT/'learning_probe/PREPARATION_CONFIRMATION.json',ROOT/'learning_probe/reverse/CONFIRMATION.json']
labels=['Source neural + duality\n64 source, 0 target',
        'Source Gaussian + duality\n64 source, 0 target',
        'Target neural\n0 source, 64 target',
        'Target Gaussian\n0 source, 64 target',
        'Incorrect bridge\n64 source, 0 target']
keys=['source_neural_duality','source_GLS_duality','target_only_neural_equal_total',
      'target_only_GLS_equal_total','wrong_pairing_neural_control']
colors=['#0072B2','#009E73','#E69F00','#666666','#CC79A7']
fig,axes=plt.subplots(1,2,figsize=(12.4,5.3),sharex=True,sharey=True)
for ax,path,title in zip(axes,files,[r'$SU(2)_3\rightarrow SU(3)_2$',r'$SU(3)_2\rightarrow SU(2)_3$']):
    data=json.loads(path.read_text())
    for j,(key,color) in enumerate(zip(keys,colors)):
        values=np.array([row['RRMS'][key] for row in data['results']])*100
        ax.scatter(values,j+np.linspace(-.13,.13,len(values)),s=35,color=color,alpha=.75,zorder=3)
        ax.scatter([values.mean()],[j],marker='D',s=55,color='black',zorder=4)
        ax.annotate(f'{values.mean():.2f}%',(values.mean(),j),xytext=(0,11),textcoords='offset points',ha='center',fontsize=8)
    ax.set_xscale('log');ax.set_xlim(.2,220);ax.set_ylim(4.45,-.6)
    ax.set_yticks(range(len(labels)),labels,fontsize=9)
    ax.set_title(title,fontsize=13)
    ax.set_xlabel('Held-out target relative RMS error (%) — logarithmic scale',fontsize=9)
    ax.set_xticks([.3,1,3,10,30,100]);ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
    ax.grid(axis='x',which='major',color='#dddddd',linewidth=.6)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
fig.suptitle('Unknown preparations learned on one side predict the paired theory',fontsize=14,y=.98)
fig.text(.5,.025,'Controlled operator-completion benchmark; public KZ and pairing data. Dots: five frozen families; diamonds: means.\nSource transfer uses zero target observations. Equal-total target training is more accurate; no universal acquisition saving is claimed.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.11,1,.94])
out=ROOT/'manuscript';out.mkdir(exist_ok=True)
fig.savefig(out/'capstone_learning.png',dpi=200,bbox_inches='tight')
fig.savefig(out/'capstone_learning.svg',bbox_inches='tight')
print(out/'capstone_learning.png')
