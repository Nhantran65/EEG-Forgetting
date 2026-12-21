from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
def read(name):
    with (out/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def save(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(out/(name+'.'+ext),dpi=200,bbox_inches="tight")


ink,teal,orange,blue='#172e44','#006a69','#b84c19','#57678a'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#b4c2cd','text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'font.size':10,'pdf.fonttype':42})
fig,(a,b)=plt.subplots(1,2,figsize=(11,3.7),layout="constrained")
panel=read("panel")
dd={(r['cohort'],r['metric']):float(r['mean']) for r in read("dreem")}
cal={(r['test'],r['method']):float(r['brier']) for r in read("calibration")}
cs=['dodh','dodo']
for j,(title,c,key,pk) in enumerate([('Same scorer',teal,'same','manual'),('Independent draws',orange,'independent','independent')]):
    v=[np.mean([float(r[pk]) for r in panel])]+[dd[x,key] for x in cs]
    bars=a.bar(np.arange(3)+.33*(j-.5),v,width=.31,color=c,label=title)
    a.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
a.set(xticks=range(3),xticklabels=['PSG-IPA\n5 records','DOD-H\n25 records','DOD-O\n55 records'],ylim=(0,31),ylabel='Changes per 100 adjacent epoch pairs')
a.set_title('A   |   Counting sleep-stage changes',loc='left',fontweight='bold',pad=11)
a.legend(loc='upper left',frameon=False,ncol=2,fontsize=9)
for j,(x,c,label) in enumerate(zip(cs,[teal,orange],['DOD-H','DOD-O'])):
    vals=[dd[x,'brier_independent']]+[cal[x,k] for k in ['Panel','TV','logit_marginal','logit_plus_panel']]
    y=np.arange(5)+.15*(j-.5)
    b.scatter(vals,y,color=c,label=label,s=35)
b.set(yticks=np.arange(5),yticklabels=['Independent','Same scorer','Total variation','Calibrated marginals','Calibrated + panel'],xlabel='Held-out scorer Brier loss   (lower is better)',ylim=(5.2,-.5),xlim=(.067,.127))
b.set_title('B   |   Predicting another scorer',loc='left',fontweight='bold',pad=11)
b.legend(loc='lower right',ncol=2,frameon=False,fontsize=9)
for ax in (a,b):
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
a.grid(axis='y',alpha=.18)
b.grid(axis='x',alpha=.18)
save(fig,'evidence')

fig,axes=plt.subplots(1,2,figsize=(10.7,3.9),layout='constrained',sharey=True)
for ax,cohort,label in zip(axes,cs,['DOD-H  ·  22 aligned records','DOD-O  ·  55 aligned records']):
    rows=sorted([r for r in read('models') if r['cohort']==cohort],key=lambda r:float(r['agreement']),reverse=True)
    ref=float(rows[0]['human_rate'])
    ax.axvline(ref,color=ink,ls='--',lw=1.5)
    for i,r in enumerate(rows):
        v=float(r['model_rate'])
        c=teal if v<=ref else orange
        ax.plot([ref,v],[i,i],lw=2.3,color=c)
        ax.scatter(v,i,color=c,s=38)
        ax.text(18,i,r['model'].replace('_et_Al','').replace('_et_al','').replace('MixedNeuralNetwork','Mixed NN'),va='center',fontsize=9)
        ax.text(28.9,i,f"{float(r['agreement']):.2f}%",va="center",ha="right",fontsize=9)
    ax.text(ref,-.72,f'Panel {ref:.2f}',ha='center',fontsize=9)
    ax.text(18,-.72,'Model',fontsize=9)
    ax.text(28.9,-.72,'Agreement',ha='right',fontsize=9)
    ax.set(xticks=[9,11,13,15,17],yticks=[],ylim=(5.55,-1.2),xlim=(8.8,29.2),xlabel='Changes per 100 adjacent epoch pairs')
    ax.set_title(label,loc='left',fontweight='bold',pad=10)
save(fig,'models')
