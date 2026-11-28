"""Regenerate publication-ready figures and aggregate tables from solver histories."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sparseopt.solvers import METHODS

COLORS=dict(zip(METHODS,['#767676','#4775AC','#D28F35','#9B74B7','#148573','#B34C4C']))
STYLES=dict(zip(METHODS,['--','-','-.',':','-','--']))
DISPLAY={'Restart-FISTA':'R-FISTA','BP-FISTA-no-restart':'BP-FISTA (no restart)'}
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif','Liberation Serif'],
 'mathtext.fontset':'stix','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,
 'legend.fontsize':8,'figure.dpi':150,'savefig.dpi':300,'pdf.fonttype':42,'svg.fonttype':'none'})


def save(fig,out,name):
    for ext in ('png','pdf','svg'): fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',pad_inches=.10)
    plt.close(fig)


def label(method): return DISPLAY.get(method,method)


def legend(fig,methods=METHODS,ncol=3):
    handles=[Line2D([0],[0],color=COLORS[m],ls=STYLES[m],lw=2,label=label(m)) for m in methods]
    fig.legend(handles=handles,loc='upper center',ncol=ncol,frameon=False,bbox_to_anchor=(.5,1.015))


def curve(ax,h,xkey,ykey,methods=METHODS):
    for m in methods:
        a=h[h.method==m].sort_values('iteration')
        if a.empty: continue
        xx=a[xkey].to_numpy()+1 if xkey=='iteration' else np.maximum(a[xkey].to_numpy(),1e-7)
        yy=np.maximum(a[ykey].to_numpy(),1e-14)
        ax.loglog(xx,yy,color=COLORS[m],ls=STYLES[m],lw=2.1 if m=='BP-FISTA' else 1.35)
        if a.relative_kkt.iloc[-1]>1e-6: ax.plot(xx[-1],yy[-1],marker='x',color=COLORS[m],ms=5)
    if ykey=='relative_kkt': ax.axhline(1e-6,color='black',ls=':',lw=.8,alpha=.5)
    ax.set_xlabel('Iteration + 1' if xkey=='iteration' else 'Elapsed time (s)')
    ax.set_ylabel('Relative KKT residual' if ykey=='relative_kkt' else 'Certified upper bound on objective gap')


def condition_plots(s,h,out):
    a=s[s.study=='condition']; hh=h[h.study=='condition']
    if a.empty: return
    fig,axs=plt.subplots(2,3,figsize=(11.1,6.1),sharey=True)
    for i,mode in enumerate(('between','within')):
        for j,k in enumerate((10,100,1000)):
            ax=axs[i,j]; v=hh[(hh['mode']==mode)&(hh.kappa==k)&(hh.seed==123)]
            curve(ax,v,'iteration','relative_kkt');ax.set_title(f'{mode.capitalize()}-block, '+r'$\kappa$'+f' = {k:,}')
            if j: ax.set_ylabel('')
    legend(fig,ncol=3);fig.subplots_adjust(top=.84,hspace=.42,wspace=.25)
    save(fig,out,'01_condition_convergence')
    fig,axs=plt.subplots(1,2,figsize=(8.3,3.6))
    for ax,mode in zip(axs,('between','within')):
        curve(ax,hh[(hh['mode']==mode)&(hh.kappa==1000)&(hh.seed==123)],'seconds','objective_gap_upper')
        ax.set_title(f'{mode.capitalize()}-block, '+r'$\kappa=1000$')
    axs[1].set_ylabel('');legend(fig,ncol=3);fig.subplots_adjust(top=.76,wspace=.25)
    save(fig,out,'02_objective_gap_vs_time')
    fig,axs=plt.subplots(1,2,figsize=(8.7,3.6),sharey=True)
    for ax,mode in zip(axs,('between','within')):
        z=a[a['mode']==mode]; ks=[10,100,1000]
        for m in METHODS:
            group=z[z.method==m].groupby('kappa'); med=group.iterations.median().reindex(ks)
            ax.plot(ks,med,color=COLORS[m],ls=STYLES[m],marker='o',markersize=4,lw=1.6)
            caps=group.converged.apply(lambda q:not bool(q.all())).reindex(ks,fill_value=False)
            ax.scatter(np.asarray(ks)[caps],med[caps],color=COLORS[m],marker='x',s=65,zorder=5)
        ax.set_xscale('log');ax.set_yscale('log');ax.set_xticks(ks,labels=['10','100','1,000']);ax.set_title(f'{mode.capitalize()}-block conditioning')
        ax.set_xlabel('Population covariance condition number');ax.axhline(1500,color='grey',ls=':',lw=.8)
    axs[0].set_ylabel('Median iterations (including caps)');legend(fig,ncol=3);fig.subplots_adjust(top=.77,wspace=.22)
    save(fig,out,'03_condition_iteration_summary')
    fig,axs=plt.subplots(1,2,figsize=(8.0,3.1),sharey=True)
    for ax,mode in zip(axs,('between','within')):
        z=a[(a.method=='BP-FISTA')&(a['mode']==mode)].groupby('kappa').median(numeric_only=True)
        ax.loglog(z.index,z.condition_hessian_bound,'o-',color='#767676',label='Original bound')
        ax.loglog(z.index,z.preconditioned_condition_bound,'s-',color=COLORS['BP-FISTA'],label='Preconditioned bound')
        ax.set_xticks([10,100,1000],labels=['10','100','1,000']);ax.set_title(f'{mode.capitalize()}-block conditioning');ax.set_xlabel('Population covariance condition number')
    axs[0].set_ylabel('Condition number of Hessian bound');axs[0].legend(frameon=False,loc='upper left');fig.tight_layout()
    save(fig,out,'04_preconditioning_effect')


def scale_plot(s,out):
    a=s[s.study=='scale']
    if a.empty:return
    fig,axs=plt.subplots(1,2,figsize=(8.3,3.5))
    for m in METHODS:
        z=a[a.method==m].sort_values('n_train');xx=z.n_train
        for ax,key in zip(axs,('iterations','seconds')):ax.loglog(xx,z[key],marker='o',color=COLORS[m],ls=STYLES[m],lw=1.6,ms=4)
    for ax in axs: ax.set_xticks([1000,5000,20000],labels=['1k / 30','5k / 100','20k / 300']);ax.set_xlabel('Samples / features')
    axs[0].set_ylabel('Iterations to tolerance');axs[1].set_ylabel('Elapsed time (s)');legend(fig,ncol=3);fig.subplots_adjust(top=.78,wspace=.34)
    save(fig,out,'05_scalability')


def sensitivity_plot(s,out):
    a=s[s.study=='sensitivity']
    if a.empty:return
    fig,axs=plt.subplots(1,2,figsize=(8.0,3.4))
    for ax,key,fmt,title,cmap in zip(axs,['macro_f1','nonzero_features'],['.3f','.0f'],['Validation macro-F1','Retained features'],['viridis','YlGnBu']):
        z=a.pivot(index='alpha',columns='lambda_fraction',values=key).sort_index()
        im=ax.imshow(z.to_numpy(),cmap=cmap,aspect='auto');ax.grid(False);ax.set_xticks(range(len(z.columns)),labels=[f'{x:g}' for x in z.columns]);ax.set_yticks(range(len(z.index)),labels=[f'{x:g}' for x in z.index]);ax.set_xlabel(r'$\lambda/\lambda_{\max}$');ax.set_ylabel(r'$\alpha$');ax.set_title(title)
        norm=im.norm
        for i in range(len(z.index)):
            for j in range(len(z.columns)):
                val=z.iloc[i,j];rgba=im.cmap(norm(val));bright=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                ax.text(j,i,format(val,fmt),ha='center',va='center',color='black' if bright>.5 else 'white',fontweight='bold')
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.tight_layout();save(fig,out,'06_regularization_sensitivity')


def real_plots(s,h,out,study):
    a=s[s.study==study];hh=h[h.study==study]
    if a.empty:return
    fig,axs=plt.subplots(1,2,figsize=(8.6,3.6))
    fold=int(a.fold.min());curve(axs[0],hh[hh.fold==fold],'iteration','relative_kkt');curve(axs[1],hh[hh.fold==fold],'seconds','objective_gap_upper');legend(fig,ncol=3);fig.subplots_adjust(top=.77,wspace=.45)
    save(fig,out,f'07_{study}_convergence_fold{fold}')
    fig,axs=plt.subplots(1,2,figsize=(8.4,3.4))
    for i,m in enumerate(METHODS):
        z=a[a.method==m];xx=np.full(len(z),i)+np.linspace(-.10,.10,len(z))
        axs[0].scatter(xx,z.iterations,s=17,color=COLORS[m],alpha=.85)
        axs[0].plot([i-.22,i+.22],[z.iterations.median()]*2,color='black',lw=1.4)
        axs[1].scatter(xx,z.auroc,s=17,color=COLORS[m],alpha=.85)
        axs[1].plot([i-.22,i+.22],[z.auroc.median()]*2,color='black',lw=1.4)
    axs[0].set_yscale('log');axs[0].set_ylabel('Iterations (including caps)');axs[1].set_ylabel('Held-out AUROC')
    for ax in axs:ax.set_xticks(range(len(METHODS)),labels=[label(m).replace(' (no restart)','\n(no restart)') for m in METHODS],rotation=28,ha='right')
    fig.tight_layout();save(fig,out,f'08_{study}_fold_summary')


def aggregate(s,h,out):
    cols=['iterations','seconds','relative_kkt','objective','objective_gap_upper','nonzero_features','nonzero_groups']
    cols += [c for c in ('accuracy','balanced_accuracy','macro_f1','auroc','auprc','brier') if c in s]
    keys=['study','mode','kappa','method']
    g=s[s.study!='sensitivity'].groupby(keys,dropna=False)
    d=g[cols].agg(['mean','std','median']);d.columns=['_'.join(c) for c in d.columns]
    d['converged_runs']=g.converged.sum();d['runs']=g.converged.count();d.reset_index().to_csv(out/'aggregate.csv',index=False)
    hits=[]
    for (case,method),z in h.groupby(['case_id','method']):
        for tol in (1e-4,1e-6):
            good=z[z.relative_kkt<=tol].sort_values('iteration')
            hits.append(dict(case_id=case,method=method,threshold=tol,reached=not good.empty,iteration=good.iteration.iloc[0] if not good.empty else np.nan,seconds=good.seconds.iloc[0] if not good.empty else np.nan))
    pd.DataFrame(hits).to_csv(out/'time_to_tolerance.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);args=p.parse_args()
    path=Path(args.input);s=pd.read_csv(path/'summary.csv');h=pd.read_csv(path/'history.csv.gz');out=path/'figures';out.mkdir(exist_ok=True)
    condition_plots(s,h,out);scale_plot(s,out);sensitivity_plot(s,out);real_plots(s,h,out,'diagnostic');real_plots(s,h,out,'physionet');aggregate(s,h,path)
    print(f'Generated figures and aggregate tables in {path}')

if __name__=='__main__':main()
