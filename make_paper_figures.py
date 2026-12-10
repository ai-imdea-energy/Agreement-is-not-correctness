#!/usr/bin/env python3
"""Draw the three figures of the paper from the deep-run result tables.

  python make_paper_figures.py --tables results/deep/tables --out figures

Fig. 1 (fig0.png): panel (a) is an illustration, panel (b) reads
  C1_metrics_vs_truth_controls.csv (rows of Table 3).
Fig. 2 (fig1.png): B1_correctness_bench_default.csv and all_scores.csv.
Fig. 3 (fig2.png): all_scores.csv, benchmark versions latent_0/600/2400 and default.
"""
import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--tables', default='results/deep/tables')
ap.add_argument('--out', default='figures')
args = ap.parse_args()
T, OUT = args.tables, args.out
os.makedirs(OUT, exist_ok=True)

# ---------- Fig. 1: standard metrics are blind to magnitude
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.edgecolor':'#555','axes.linewidth':0.6})
INK='#222'; GRID='#e6e6e6'; BLUE='#257de0'; ORANGE='#f47230'; GREEN='#00b894'
fig,(a,b)=plt.subplots(1,2,figsize=(6.3,2.55),gridspec_kw=dict(width_ratios=[1,1.25]))
# (a) illustration
t=np.array([-3200,-2500,-1800,-1000,-400,0,600,1200])
e=np.array([90,-70,60,-80,50,-40,70,-60])
a.axline((0,0),slope=1,color=BLUE,lw=0.9,ls='--'); a.axline((0,0),slope=0.5,color=ORANGE,lw=0.9,ls='--')
a.scatter(t,t+e,s=22,color=BLUE,edgecolor='white',lw=0.6,zorder=3,label='Correct: b ≈ 1, r = 0.99')
a.scatter(t,0.5*t+e/2,s=22,marker='s',color=ORANGE,edgecolor='white',lw=0.6,zorder=3,label='Half size: b ≈ 0.5, r = 0.99')
a.set_xlim(-3500,1500); a.set_ylim(-3500,1500)
a.set_xlabel('True effect of a driver in one hour (MW)'); a.set_ylabel('Effect credited by the explanation (MW)')
a.set_title('(a) Same timing, different size (illustration)',fontsize=7.5,loc='left',color=INK)
a.legend(fontsize=6,frameon=False,loc='lower right')
a.set_xticks([-3000,-1500,0,1500]); a.set_yticks([-3000,-1500,0,1500])
a.grid(True,color=GRID,lw=0.5); a.set_axisbelow(True)
for s in ['top','right']: a.spines[s].set_visible(False)
# (b) Table 2 rows: original, x0.5, x1.5
mets=['Magnitude correctness\n(needs truth)','Pattern r (needs truth)','Recall@10','Deletion','Insertion','Faithfulness corr.','Relative infidelity']
C1=pd.read_csv(os.path.join(T,'C1_metrics_vs_truth_controls.csv'),index_col=0)
cols=['magnitude_correctness_mean','pattern_correctness_mean','recall_at_10_mean','deletion_mean','insertion_mean','faithfulness_correlation_mean','relative_infidelity_mean']
rows={'TreeSHAP':'XGBoost, TreeSHAP','× 0.5':'control: halved','× 1.5':'control: times 1.5'}
vals={k:[round(float(C1.loc[r,c]),2) for c in cols] for k,r in rows.items()}
sty={'TreeSHAP':(BLUE,'o',30),'× 0.5':(ORANGE,'s',26),'× 1.5':(GREEN,'D',22)}
y=np.arange(len(mets))[::-1]
for k,(c,m,s) in sty.items():
    b.scatter(vals[k],y,color=c,marker=m,s=s,edgecolor='white',lw=0.6,zorder=3,label=k)
for i,yy in enumerate(y):
    v=[vals[k][i] for k in vals]
    same=max(v)-min(v)<1e-9
    b.text(1.02,yy,'same' if same else 'changes',fontsize=6,va='center',color='#666' if same else INK,fontweight='normal' if same else 'bold',transform=b.get_yaxis_transform())
b.set_yticks(y); b.set_yticklabels(mets,fontsize=6.5); b.set_xlim(0,1)
b.set_xlabel('Score (copies of the same XGBoost explanation)')
b.set_title('(b) Rescaled copies: what each metric reports',fontsize=7.5,loc='left',color=INK)
b.grid(True,axis='x',color=GRID,lw=0.5); b.set_axisbelow(True)
for s in ['top','right']: b.spines[s].set_visible(False)
b.legend(fontsize=6,frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(0.45,-0.2),handletextpad=0.3)
fig.tight_layout(w_pad=1.0); fig.subplots_adjust(right=0.91)
fig.savefig(os.path.join(OUT,'fig0.png'),dpi=300); plt.close()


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

# ---------- Figure 1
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

# ---------- Figure 2
lat={'latent_0':0,'latent_600':600,'default':1200,'latent_2400':2400}
d=b[b.condition.isin(lat)].copy(); d['L']=d.condition.map(lat)
g=d[d.explainer.isin(order)].groupby(['explainer','L'])[['magnitude_correctness','share_demand history']].agg(['mean','std'])
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.3,2.3))
for e in order:
    x=[0,600,1200,2400]
    for ax,col in [(a1,'magnitude_correctness'),(a2,'share_demand history')]:
        m=g.loc[e][(col,'mean')].values; sd=g.loc[e][(col,'std')].values
        ax.fill_between(x,m-sd,m+sd,color=C[e],alpha=0.10,lw=0)
        ax.plot(x,m,color=C[e],lw=1.4,marker=M[e],ms=4,mec='white',mew=0.6,label=e)
for ax,t,yl in [(a1,'(a) Magnitude correctness','Magnitude correctness'),(a2,'(b) Credit given to demand history','Share of absolute attribution')]:
    ax.set_xticks([0,600,1200,2400]); ax.set_xlabel('Strength of the hidden driver (MW per unit)'); ax.set_ylabel(yl)
    ax.set_title(t,fontsize=7.5,loc='left',color=INK); style(ax)
a2.legend(fontsize=5.8,frameon=False,loc='center left',bbox_to_anchor=(1.0,0.5),handlelength=1.6)
fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(OUT,'fig2.png'),dpi=300); plt.close()


print('Figures written to', OUT)
