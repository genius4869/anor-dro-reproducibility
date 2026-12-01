"""Figures 6--8, adapted from the approved November 30 manuscript plotting script."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
MODELS=['AD','AM','DRO-S','SAA-D','SAA-S'];INTERNAL=['AD','AM','DRO_S','SAA_D','SAA_S']
COLORS=dict(zip(MODELS,['#6F4CC3','#F58518','#72B7B2','#4C78A8','#939CA7']))
MARKERS=dict(zip(MODELS,['o','s','^','D','X']));LINES=dict(zip(MODELS,['-','-','-','--',':']))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'axes.titlesize':14,'legend.fontsize':13.5,'xtick.labelsize':13,'ytick.labelsize':13,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,'text.color':'#242830','axes.labelcolor':'#242830','xtick.color':'#424750','ytick.color':'#424750'})
def style(ax,ymax,step):
 ax.set_ylim(0,ymax);ax.set_yticks(np.arange(0,ymax+.01,step));ax.set_axisbelow(True);ax.grid(axis='y',color='#B8BEC6',linewidth=.7,alpha=.32)
 for spine in ax.spines.values():spine.set_linewidth(.8);spine.set_color('#424750')
 ax.tick_params(length=3.5,width=.8)
def legend(fig,lines=False):
 handles=[Line2D([],[],color=COLORS[m],marker=MARKERS[m],ls=LINES[m],lw=2.1,ms=6,label=m) for m in MODELS] if lines else [Patch(facecolor=COLORS[m],edgecolor='none',label=m) for m in MODELS]
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.99),ncol=5,frameon=False,columnspacing=1.5,handlelength=1.5,handletextpad=.5)
def vals(data,cohort):return 100*data[data.cohort==cohort].set_index('method').loc[INTERNAL].mean_regret.to_numpy()
def draw(root,kind,data):
 records=[]
 if kind=='reliability':
  fig,axs=plt.subplots(1,3,figsize=(9.4,4.05),sharey=True);fig.subplots_adjust(left=.082,right=.985,bottom=.11,top=.735,wspace=.13);legend(fig)
  for ax,(setting,name),letter in zip(axs,[('A','Platform more reliable'),('B','Retailer more reliable'),('C','Equal shifts')],'abc'):
   for x,m,v in zip(range(5),MODELS,vals(data,setting)):
    ax.bar(x,v,width=.72,color=COLORS[m],zorder=3);ax.annotate(f'{v:.1f}',(x,v),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=12.6,zorder=5);records.append(dict(setting=setting,environment=name,model=m,mean_regret_pct=v,n=1200))
   style(ax,45,10);ax.set_xlim(-.6,4.6);ax.set_xticks([]);ax.set_title(f'({letter}) {name}',fontsize=13.6,pad=12)
  axs[0].set_ylabel('Mean cost regret (%)',labelpad=8)
 elif kind=='shape':
  fig,axs=plt.subplots(1,2,figsize=(9.4,4.05),sharey=True);fig.subplots_adjust(left=.082,right=.985,bottom=.14,top=.755,wspace=.13);legend(fig);centers=np.array([0.,1.30]);offsets=np.arange(-2,3)*.205
  for ax,a,letter in zip(axs,[.6,.9],'ab'):
   for center,(shape,name) in zip(centers,[('skew','Skewness'),('tail','Upper tail')]):
    for offset,m,v in zip(offsets,MODELS,vals(data,f'alpha{a}_{shape}')):
     ax.bar(center+offset,v,width=.175,color=COLORS[m],zorder=3);ax.annotate(f'{v:.1f}',(center+offset,v),xytext=(0,4),textcoords='offset points',ha='center',va='bottom',fontsize=12,zorder=5);records.append(dict(alpha=a,difference=name,model=m,mean_regret_pct=v,n=800))
   style(ax,27,5);ax.set_xlim(-.58,1.88);ax.set_xticks(centers,['Skewness','Upper tail']);ax.tick_params(axis='x',length=0,pad=9);ax.set_title(rf'({letter}) $\alpha = {a:.1f}$',pad=10)
  axs[0].set_ylabel('Mean cost regret (%)',labelpad=8)
 else:
  fig,axs=plt.subplots(1,2,figsize=(9.4,4.2));fig.subplots_adjust(left=.082,right=.985,bottom=.165,top=.76,wspace=.25);legend(fig,True)
  for ax,theta,name,letter,ymax,step in zip(axs,[0.,.3],['Unbiased','Biased'],'ab',[8,40],[2,10]):
   for m,internal in zip(MODELS,INTERNAL):
    counts=[10,20,50,100];values=[vals(data,f'NR{n}_theta{theta}')[INTERNAL.index(internal)] for n in counts]
    ax.plot(counts,values,color=COLORS[m],marker=MARKERS[m],linestyle=LINES[m],lw=2.1,markersize=6,markeredgecolor='white',markeredgewidth=.65,zorder=3)
    for n,v in zip(counts,values):records.append(dict(setting=name,theta=theta,nr=n,model=m,mean_regret_pct=v,n=400))
   style(ax,ymax,step);ax.set_xlim(4,106);ax.set_xticks([10,20,50,100]);ax.set_xlabel(r'Retailer sample size $N_R$',labelpad=9);ax.set_title(rf'({letter}) {name} ($\theta={theta:g}$)',pad=10);ax.set_ylabel('Mean cost regret (%)',labelpad=8)
 for ext in ['png','pdf','svg']:fig.savefig(root/'outputs'/('figure.'+ext),dpi=300,facecolor='white')
 plt.close(fig);out=pd.DataFrame(records);out.to_csv(root/'outputs/figure_data.csv',index=False);return out
