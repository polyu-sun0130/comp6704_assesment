"""Run the same solvers on a genuine, previously verified canonical PhysioNet store."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from sparseopt.physionet import extract,checked_folds,fold_features,sha256
from sparseopt.experiment import fit_case,make_problem,classification,save_tables
from sparseopt.solvers import solve,METHODS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True); p.add_argument('--splits',required=True); p.add_argument('--out',required=True)
    p.add_argument('--tol',type=float,default=1e-6); p.add_argument('--max-iter',type=int,default=1500)
    p.add_argument('--threads',type=int,default=1); p.add_argument('--tune',action='store_true',help='Optional validation-only lambda/alpha grid; same choice for all methods')
    a=p.parse_args(); out=Path(a.out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'{out}: choose an unused output directory')
    if not Path(a.data).is_file() or not Path(a.splits).is_dir(): raise FileNotFoundError('Need original canonical NPZ and its original split directory; no synthetic fallback.')
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=a.threads):
        data=extract(a.data); folds=checked_folds(data,a.splits)
        audit=[r for _,_,f in folds for r in f]; pd.DataFrame(audit).to_csv(out/'split_audit.csv',index=False)
        print(pd.DataFrame(audit).to_string(index=False),flush=True)
        settings=dict(**vars(a),dataset='PhysioNet_Verified29',data_sha256=sha256(a.data),
                      split_sha256={f'fold_{i}':sha256(Path(a.splits)/f'fold_{i}.json') for i in range(1,6)},
                      canonical_rows=len(data['subject']),canonical_counts={str(k):int(v) for k,v in zip(*np.unique(data['condition'],return_counts=True))})
        rows=[]; hist=[]; coef=[]; tune_rows=[]
        for fold,blocks,_ in folds:
            sets,sizes,names=fold_features(data,blocks); X,y=sets['tr']; Xv,yv=sets['va']; Xt,yt=sets['te']
            alpha,fraction=.5,.03
            if a.tune:
                best=(-np.inf,None)
                for al in (.2,.5,.8):
                    for fr in (.01,.03,.08,.2):
                        problem=make_problem(X,y,sizes,al,fr); sol=solve(problem,'BP-FISTA',a.tol,a.max_iter)
                        met=classification(sol.theta,Xv,yv)
                        tune_rows.append(dict(fold=fold,alpha=al,lambda_fraction=fr,converged=sol.converged,**met))
                        if sol.converged and met['macro_f1']>best[0]: best=(met['macro_f1'],(al,fr))
                if best[1] is None: raise RuntimeError('No validation candidate converged')
                alpha,fraction=best[1]
            case=dict(case_id=f'physionet_fold{fold}',study='physionet',dataset='PhysioNet_Verified29',mode='real',kappa=np.nan,seed=123,fold=fold)
            r,h,c=fit_case(case,X,y,sizes,alpha=alpha,fraction=fraction,tol=a.tol,max_iter=a.max_iter,test=(Xt,yt))
            rows.extend(r);hist.extend(h);coef.extend(c)
            save_tables(out,rows,hist,coef,settings)
            (out/'feature_names.json').write_text(json.dumps(names+['intercept'],indent=2)+'\n')
            if tune_rows: pd.DataFrame(tune_rows).to_csv(out/'validation_tuning.csv',index=False)
        print(f'Completed genuine five-fold study, {len(rows)} solver runs.',flush=True)

if __name__=='__main__': main()
