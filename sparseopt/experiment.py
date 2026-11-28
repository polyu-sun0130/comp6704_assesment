"""Experiment runner, common metrics, result serialization."""
from pathlib import Path
import json, platform, sys
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.special import expit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss
from .problem import SparseGroupLogistic
from .solvers import solve, METHODS


def make_problem(X,y,sizes,alpha=.5,fraction=.03):
    p = SparseGroupLogistic(X,y,sizes,1.,1.)
    lam = p.lambda_max(alpha)*fraction
    if lam <= 0: raise ValueError('Degenerate lambda_max')
    p.set_regularization(alpha*lam,(1.-alpha)*lam)
    return p


def classification(theta,X,y):
    score=expit(X@theta[:-1]+theta[-1]); pred=(score>=.5).astype(int)
    return dict(accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),
                macro_f1=f1_score(y,pred,average='macro',zero_division=0),auroc=roc_auc_score(y,score),
                auprc=average_precision_score(y,score),brier=brier_score_loss(y,score))


def fit_case(case, X,y,sizes,methods=METHODS,alpha=.5,fraction=.03,tol=1e-6,max_iter=1500,test=None):
    problem=make_problem(X,y,sizes,alpha,fraction)
    eig=np.linalg.eigvalsh(problem.H)
    cond=float(eig[-1]/max(eig[0],1e-15))
    d=problem.preconditioner(); inv=1./np.sqrt(d)
    peig=np.linalg.eigvalsh(problem.H*inv[:,None]*inv[None,:])
    pcond=float(peig[-1]/max(peig[0],1e-15))
    result=[]; histories=[]; coefficients=[]
    solutions=[]
    for method in methods:
        sol=solve(problem,method,tol,max_iter)
        cert=problem.dual_certificate(sol.theta)
        solutions.append((sol,cert))
    upper=min(s.history[-1]['objective'] for s,_ in solutions)
    lower=max(c['dual_lower'] for _,c in solutions)
    if lower>upper+1e-9: raise RuntimeError('Dual bound above best primal')
    for s,c in solutions:
        h=s.history[-1]; w=s.theta[:-1]
        row=dict(**case,method=s.method,n_train=len(y),p=X.shape[1],alpha=alpha,lambda_fraction=fraction,
                 lambda1=problem.lam1,lambda2=problem.lam2,condition_hessian_bound=cond,
                 preconditioned_condition_bound=pcond,iterations=h['iteration'],seconds=h['seconds'],
                 setup_seconds=s.setup_seconds,objective=h['objective'],relative_kkt=h['relative_kkt'],
                 converged=s.converged,stopping_tol=tol,max_iter=max_iter,restarts=s.restarts,
                 inner_iterations=s.inner_iterations,nonzero_features=int(np.count_nonzero(np.abs(w)>1e-8)),
                 nonzero_groups=sum(int(np.linalg.norm(w[g])>1e-8) for g in problem.groups),
                 best_primal=upper,dual_lower_best=lower,reference_certificate_gap=upper-lower,
                 objective_gap_upper=max(0.,h['objective']-lower),**c)
        if test is not None: row.update(classification(s.theta,*test))
        result.append(row)
        for entry in s.history:
            histories.append(dict(**case,method=s.method,**entry,objective_gap_upper=max(0.,entry['objective']-lower),
                                  objective_gap_to_best=max(0.,entry['objective']-upper)))
        coefficients.extend(dict(**case,method=s.method,feature=j,coefficient=float(v)) for j,v in enumerate(s.theta))
        print(f"{case['case_id']:35s} {s.method:20s} it={h['iteration']:5d} kkt={h['relative_kkt']:.2e} sec={h['seconds']:.3f} {'OK' if s.converged else 'CAP'}",flush=True)
    return result,histories,coefficients


def save_tables(out,rows,histories,coefficients,settings):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(histories).to_csv(out/'history.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(coefficients).to_csv(out/'coefficients.csv',index=False)
    (out/'settings.json').write_text(json.dumps(dict(**settings,python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pandas=pd.__version__),indent=2)+'\n')
