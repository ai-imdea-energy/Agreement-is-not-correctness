#!/usr/bin/env python3
"""Draw Figs. 2 and 3 of the paper from the deep-run result tables.

  python make_paper_figures.py --tables results/deep_pipeline/deep/tables --out figures

Fig. 1 is an illustration drawn in the paper itself (constructed values), so it is not made here.
Fig. 2 (fig1.png): B1_correctness_bench_default.csv and all_scores.csv.
Fig. 3 (fig2.png): all_scores.csv, benchmark versions latent_0/600/2400 and default.
"""
import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--tables', default='results/deep_pipeline/deep/tables')
ap.add_argument('--out', default='figures')
args = ap.parse_args()
T, OUT = args.tables, args.out
os.makedirs(OUT, exist_ok=True)

# ---------- Fig. 2 and Fig. 3
s=pd.read_csv(os.path.join(T,'all_scores.csv')); b=s[(s.family=='bench')&(s.variant=='with lags')]
order=['TFT, SHAP','Transformer, SHAP','RETAIN, SHAP','LSTM, SHAP','RETAIN, exact intrinsic','Ridge, exact','XGBoost, TreeSHAP']
C={'TFT, SHAP':'#257de0','Transformer, SHAP':'#f47230','RETAIN, SHAP':'#00b894','LSTM, SHAP':'#f2a600','RETAIN, exact intrinsic':'#ee7fac','Ridge, exact':'#6a4ce2','XGBoost, TreeSHAP':'#008a17'}
M={'TFT, SHAP':'o','Transformer, SHAP':'s','RETAIN, SHAP':'D','LSTM, SHAP':'^','RETAIN, exact intrinsic':'v','Ridge, exact':'X','XGBoost, TreeSHAP':'P'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.edgecolor':'#555','axes.linewidth':0.6,'xtick.color':'#333','ytick.color':'#333','axes.labelcolor':'#222'})
INK='#222'; GRID='#e6e6e6'
def style(ax):
    ax.grid(True,color=GRID,lw=0.5); ax.set_axisbelow(True)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)

# ---------- Fig. 2 (fig1.png)
B1=pd.read_csv(os.path.join(T,'B1_correctness_bench_default.csv'),index_col=0)
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.3,2.55),gridspec_kw=dict(width_ratios=[1.05,1]))
for e in order:
    r=B1.loc[e]; d=b[(b.condition=='default')&(b.explainer==e)]
    a1.errorbar(r.magnitude_correctness_mean,r.model_MAE,xerr=r.magnitude_correctness_std,fmt='none',ecolor='#9a9a9a',elinewidth=0.6,capsize=1.5,zorder=1)
    a1.scatter(r.magnitude_correctness_mean,r.model_MAE,s=34,marker=M[e],color=C[e],edgecolor='white',linewidth=0.8,zorder=3)
lab={'TFT, SHAP':(0,8),'Transformer, SHAP':(0,-8),'RETAIN, SHAP':(4,7),'LSTM, SHAP':(0,7),'RETAIN, exact intrinsic':(-4,-7),'Ridge, exact':(-11,0),'XGBoost, TreeSHAP':(0,7)}
ha={'TFT, SHAP':'center','Transformer, SHAP':'center','LSTM, SHAP':'center','XGBoost, TreeSHAP':'center','RETAIN, exact intrinsic':'right','Ridge, exact':'right'}
for e in order:
    r=B1.loc[e]; a1.annotate(e,(r.magnitude_correctness_mean,r.model_MAE),xytext=lab[e],textcoords='offset points',fontsize=6.3,color=INK,ha=ha.get(e,'left'),va='center')
a1.annotate('',xy=(B1.loc['RETAIN, SHAP'].magnitude_correctness_mean-0.006,B1.loc['RETAIN, SHAP'].model_MAE),xytext=(B1.loc['RETAIN, exact intrinsic'].magnitude_correctness_mean+0.006,B1.loc['RETAIN, exact intrinsic'].model_MAE),arrowprops=dict(arrowstyle='->',color='#777',lw=0.7))
a1.set_xlim(0.28,0.86); a1.set_ylim(625,712)
a1.set_xlabel('Magnitude correctness (1 is perfect)'); a1.set_ylabel('Forecast MAE on the benchmark (MW)')
a1.set_title('(a) Accuracy against correctness',fontsize=7.5,loc='left',color=INK); style(a1)
# shares
cols=['share_direct cause_mean','share_demand history_mean','share_consequence_mean','share_irrelevant_mean']
names=['True causes','Demand history','Gas and coal','Irrelevant']
cc=['#257de0','#f47230','#00b894','#f2a600']
y=np.arange(len(order))[::-1]
left=np.zeros(len(order))
for c,n,col in zip(cols,names,cc):
    v=np.array([B1.loc[e,c] for e in order])
    a2.barh(y,v,left=left,color=col,height=0.62,edgecolor='white',linewidth=0.8,label=n)
    for yi,vi,li in zip(y,v,left):
        if vi>=0.1: a2.text(li+vi/2,yi,f'{vi*100:.0f}%',ha='center',va='center',fontsize=5.8,color='white' if col in ('#257de0','#f47230') else INK)
    left+=v
a2.set_yticks(y); a2.set_yticklabels(order,fontsize=6.3); a2.set_xlim(0,1); a2.set_xticks([0,.25,.5,.75,1]); a2.set_xticklabels(['0','25','50','75','100'])
a2.set_xlabel('Share of absolute attribution (%)'); a2.set_title('(b) Where the credit goes',fontsize=7.5,loc='left',color=INK)
for sp in ['top','right']: a2.spines[sp].set_visible(False)
a2.legend(ncol=4,fontsize=5.8,frameon=False,loc='upper center',bbox_to_anchor=(0.32,-0.2),handlelength=1,columnspacing=0.8)
fig.tight_layout(w_pad=1.2); fig.savefig(os.path.join(OUT,'fig1.png'),dpi=300); plt.close()

# ---------- Fig. 3 (fig2.png)
lat={'latent_0':0,'latent_600':600,'default':1200,'latent_2400':2400}
missing=[c for c in lat if c not in set(b.condition)]
if missing:
    print('Warning: Fig. 3 skipped, hidden-driver versions missing from all_scores.csv:', ', '.join(missing))
else:
    d=b[b.condition.isin(lat)].copy(); d['L']=d.condition.map(lat)
    g=d[d.explainer.isin(order)].groupby(['explainer','L'])[['magnitude_correctness','share_demand history']].agg(['mean','std'])
    fig,(a1,a2)=plt.subplots(1,2,figsize=(6.3,2.3))
    for e in order:
        if e not in g.index.get_level_values(0): continue
        ge=g.loc[e]; x=list(ge.index)
        for ax,col in [(a1,'magnitude_correctness'),(a2,'share_demand history')]:
            m=ge[(col,'mean')].values; sd=ge[(col,'std')].fillna(0).values
            ax.fill_between(x,m-sd,m+sd,color=C[e],alpha=0.10,lw=0)
            ax.plot(x,m,color=C[e],lw=1.4,marker=M[e],ms=4,mec='white',mew=0.6,label=e)
    for ax,t,yl in [(a1,'(a) Magnitude correctness','Magnitude correctness'),(a2,'(b) Credit given to demand history','Share of absolute attribution')]:
        ax.set_xticks([0,600,1200,2400]); ax.set_xlabel('Strength of the hidden driver (MW per unit)'); ax.set_ylabel(yl)
        ax.set_title(t,fontsize=7.5,loc='left',color=INK); style(ax)
    a2.legend(fontsize=5.8,frameon=False,loc='center left',bbox_to_anchor=(1.0,0.5),handlelength=1.6)
    fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(OUT,'fig2.png'),dpi=300); plt.close()


print('Figures written to', OUT)
