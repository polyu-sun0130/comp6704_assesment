"""Run condition-number, scaling, sensitivity and real diagnostic benchmarks."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from sparseopt.datasets import synthetic, real_diagnostic
from sparseopt.experiment import fit_case,save_tables
from sparseopt.solvers import METHODS


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',default='results/benchmarks'); a.add_argument('--tol',type=float,default=1e-6)
    a.add_argument('--max-iter',type=int,default=1500); a.add_argument('--quick',action='store_true')
    a.add_argument('--threads',type=int,default=1); a=a.parse_args()
    out=Path(a.out)
    if (out/'summary.csv').exists(): raise FileExistsError(f'{out}: choose a new output directory')
    rows=[]; histories=[]; coeff=[]
    def run(case,X,y,sizes,**kwargs):
        r,h,c=fit_case(case,X,y,sizes,tol=a.tol,max_iter=a.max_iter,**kwargs)
        rows.extend(r); histories.extend(h); coeff.extend(c)
        save_tables(out,rows,histories,coeff,vars(a))
    seeds=[123] if a.quick else [123,124,125]
    with threadpool_limits(limits=a.threads):
        for mode in ('between','within'):
            for kappa in (10,100,1000):
                for seed in seeds:
                    X,y,sizes=synthetic(1000 if a.quick else 1600,60,kappa,seed,mode)
                    run(dict(case_id=f'condition_{mode}_{kappa}_{seed}',study='condition',dataset='synthetic',mode=mode,kappa=kappa,seed=seed),X,y,sizes)
        for n,p in ((1000,30),(5000,100),(20000,300)):
            if a.quick and n>1000: continue
            X,y,sizes=synthetic(n,p,100,123,'between')
            run(dict(case_id=f'scale_{n}_{p}',study='scale',dataset='synthetic',mode='between',kappa=100,seed=123),X,y,sizes)
        X,y,sizes=synthetic(2000,60,100,123,'between')
        tr,va=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=123)
        for alpha in (.2,.5,.8):
            for fraction in (.01,.03,.08,.2):
                if a.quick and fraction!=.03: continue
                run(dict(case_id=f'sensitivity_{alpha}_{fraction}',study='sensitivity',dataset='synthetic',mode='between',kappa=100,seed=123),X[tr],y[tr],sizes,methods=('BP-FISTA',),alpha=alpha,fraction=fraction,test=(X[va],y[va]))
        for fold,X,y,Xv,yv,Xt,yt,sizes in real_diagnostic():
            if a.quick and fold>1: break
            run(dict(case_id=f'diagnostic_fold{fold}',study='diagnostic',dataset='breast_cancer_wisconsin',mode='real',kappa=np.nan,seed=123,fold=fold),X,y,sizes,test=(Xt,yt))
    print(f'Completed {len(rows)} solver runs; saved to {out}',flush=True)

if __name__=='__main__': main()
