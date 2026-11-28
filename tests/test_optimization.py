import unittest
import numpy as np
from numpy.testing import assert_allclose
from threadpoolctl import threadpool_limits
from sparseopt.problem import soft
from sparseopt.datasets import synthetic
from sparseopt.experiment import make_problem
from sparseopt.solvers import METHODS,solve


class MathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limit=threadpool_limits(limits=1)
        X,y,sizes=synthetic(300,30,30,123)
        cls.p=make_problem(X,y,sizes)
        cls.rng=np.random.default_rng(28)

    @classmethod
    def tearDownClass(cls): cls.limit.restore_original_limits()

    def test_gradient(self):
        x=self.rng.normal(size=self.p.p+1); _,g=self.p.smooth(x,True)
        eps=1e-5; eye=np.eye(len(x))
        numeric=np.array([(self.p.smooth(x+eps*v)-self.p.smooth(x-eps*v))/(2*eps) for v in eye])
        assert_allclose(g,numeric,rtol=1e-5,atol=1e-8)

    def test_global_majorization(self):
        D=self.p.preconditioner()
        self.assertGreaterEqual(np.linalg.eigvalsh(np.diag(D)-self.p.H)[0],-1e-10)
        for _ in range(10):
            a,b=self.rng.normal(size=(2,self.p.p+1)); f,g=self.p.smooth(a,True); d=b-a
            self.assertLessEqual(self.p.smooth(b),f+g@d+.5*np.sum(D*d*d)+1e-10)

    def test_metric_prox_optimality(self):
        D=self.p.preconditioner(); v=self.rng.normal(size=self.p.p+1); v[:5]=0
        out=self.p.prox(v,D)
        self.assertEqual(out[-1],v[-1]); self.assertTrue(np.all(out[:5]==0))
        for s,a in zip(self.p.groups,self.p.group_weights):
            z=out[s]; g=D[s]*(v[s]-z)
            if np.linalg.norm(z)>0:
                q=g-self.p.lam2*a*z/np.linalg.norm(z)
                nz=np.abs(z)>1e-10
                assert_allclose(q[nz],self.p.lam1*np.sign(z[nz]),atol=1e-10)
                self.assertTrue(np.all(np.abs(q[~nz])<=self.p.lam1+1e-10))
            else:
                self.assertLessEqual(np.linalg.norm(soft(g,self.p.lam1)),self.p.lam2*a+1e-10)

    def test_lambda_max(self):
        X,y,sizes=synthetic(200,18,10,7); p=make_problem(X,y,sizes)
        lam=p.lambda_max(.5); p.set_regularization(.5*lam*1.001,.5*lam*1.001)
        self.assertLess(p.residual(np.zeros(p.p+1)),1e-9)

    def test_solver_agreement_and_certificate(self):
        sols=[solve(self.p,m,tol=1e-6,max_iter=3000) for m in METHODS]
        vals=[self.p.value(s.theta) for s in sols]
        self.assertLess(max(vals)-min(vals),1e-7)
        for s in sols:
            self.assertTrue(s.converged,s.method)
            cert=self.p.dual_certificate(s.theta)
            self.assertGreaterEqual(cert['primal_dual_gap'],-1e-10)
            self.assertLess(cert['primal_dual_gap'],1e-5)
            self.assertLess(cert['dual_balance_error'],1e-10)
            self.assertLess(cert['dual_group_violation'],1e-10)
            if s.method in ('Restart-FISTA','BP-FISTA'):
                self.assertTrue(np.all(np.diff([r['objective'] for r in s.history])<=1e-11))

if __name__=='__main__': unittest.main()
