# Method derivation and interpretation notes

## Objective and convexity

Let theta=(w,b), with A=[X,1], disjoint contiguous feature groups G_g of size d_g, and positive weights c_i=a_i/n. The binary target y is in {0,1}. The objective is

F(theta) = f(theta)+g(w),

f(theta)=sum_i c_i [log(1+exp(A_i theta))-y_i A_i theta],

g(w)=lambda_1 ||w||_1 + lambda_2 sum_g sqrt(d_g)||w_g||_2.

The intercept is unpenalized. The class weights are n/(2 n_y), obtained only from training labels. Logistic loss is convex and differentiable; its Hessian is A^T diag(c_i p_i(1-p_i)) A, where p_i=sigmoid(A_i theta). This Hessian is positive semidefinite and bounded above in Loewner order by H=(1/4)A^T diag(c_i) A. Both regularizers are convex, so F is convex. No strong-convexity claim is made; rank deficiency or near separation may prevent uniform strong convexity.

## Common step and group metric

Gradient: grad f=A^T [c*(sigmoid(A theta)-y)]. Let L=lambda_max(H), with a tiny numerical safety factor. For a standard Euclidean update, eta=1/L. For the block method, define D0 as a positive block-scalar diagonal matrix: each group's scalar is the largest eigenvalue of H_gg, floored for numerical stability; the intercept has its own scalar. Let rho=max(1, lambda_max(D0^{-1/2} H D0^{-1/2})), D=(1+epsilon)rho D0. Since D0^{-1/2} H D0^{-1/2} <= rho I, H <= D. Therefore f(theta+d)<=f(theta)+grad f(theta)^T d+0.5 d^T D d globally. Off-diagonal interactions are accounted for by rho; independently using block eigenvalues without global scaling does not generally majorize the full Hessian bound.

## Metric proximal map

For positive block-scalar metric D and group scalar h_g, the metric proximal operator solves g(u)+0.5||u-v||_D^2. First soft-threshold each coordinate: s_g=sign(v_g) max(|v_g|-lambda_1/h_g,0). Then perform radial shrinkage:

u_g=max(1-lambda_2 sqrt(d_g)/(h_g ||s_g||_2),0) s_g,

with u_g=0 if s_g=0. The intercept is copied unchanged. This follows from the subdifferential of the L1 norm and group L2 norm; it is not valid as written for arbitrary unequal diagonal entries within a group.

## Acceleration and restart

With D=L I or the fixed block metric, update x_{k+1}=prox_g^D(v_k-D^{-1} grad f(v_k)); t_{k+1}=(1+sqrt(1+4t_k^2))/2; v_{k+1}=x_{k+1}+(t_k-1)/t_{k+1}(x_{k+1}-x_k). With the change of coordinates z=D^{1/2} theta, fixed-metric FISTA is ordinary FISTA on a convex composite problem with a 1-Lipschitz smooth gradient in z. Under existence of a minimizer and exact proximal steps, standard PGM has an O(1/k) objective bound and unrestarted fixed-metric FISTA has an O(1/k^2) bound in the corresponding metric. BP-FISTA adds function-based restart: if the accelerated candidate exceeds the current objective (up to floating point tolerance), set t=1 and recompute from the current iterate. This makes accepted objective values non-increasing up to numerical tolerance. The unrestarted FISTA rate does not automatically establish the same rate under arbitrary restarts; the restart improvement is evaluated empirically in this study. A smaller Hessian-bound condition number is informative but does not constitute a uniform bound on the true local Hessian condition number or the achieved iteration count.

## ADMM

Split w=z while keeping b in the smooth x=(w,b) subproblem. The scaled updates are:

1. x^{k+1}=argmin_x f(x)+(rho/2)||w-z^k+u^k||^2 (numerically solved by warm-started L-BFGS-B with reported inner status).
2. z^{k+1}=prox_{g/rho}(w^{k+1}+u^k).
3. u^{k+1}=u^k+w^{k+1}-z^{k+1}.

Residual balancing changes rho every ten outer iterations when the primal and dual residual norms differ by more than a factor ten, with corresponding scaling of u. The benchmark uses an inexact smooth subproblem and adaptive rho; classical exact fixed-rho ADMM convergence results must not be presented as an unconditional guarantee for this numerical implementation. Its candidate (z,b) is feasible for the original unconstrained problem.

## Stopping and rigorous reference bound

The common stopping quantity is ||L[theta-prox_{g/L}(theta-grad f(theta)/L)]||_2 normalized by the same quantity at the all-zero initialization. This is a proximal gradient mapping, zero exactly at a composite first-order optimum. It is measured with a common Euclidean L even for BP-FISTA and ADMM. The stopping threshold is 1e-6, capped at 1500 iterations. It is not an objective error bound by itself.

A Fenchel dual certificate is computed independently of the stopping criterion. Define q_i=c_i(r_i-y_i) for r_i in [0,1]. Dual feasibility requires sum_i q_i=0 (unpenalized intercept) and, for every group, ||soft((-X^T q)_g,lambda_1)||_2 <= lambda_2 sqrt(d_g). A feasible dual gives lower bound B=-sum_i c_i[r_i log r_i+(1-r_i)log(1-r_i)]. For each solver's final w, find the intercept root so q balances, then scale q toward zero by a factor in [0,1] until all group constraints hold. Balance and group feasibility are numerically checked. The highest feasible B across compared solvers is a shared lower bound. The lowest observed primal objective is a shared upper bound on F*. Plot F(theta_k)-B as a certified upper bound on the true objective gap, up to floating-point feasibility error. It may plateau at the reference-certificate gap even when the iterates continue to improve. No exact unknown optimum is assumed.

Lambda_max for the fixed alpha mixture is found by bisection of the same group dual condition at the intercept-only optimum. Set lambda_1=alpha*lambda and lambda_2=(1-alpha)*lambda, lambda=fraction*lambda_max. This avoids arbitrarily changing the penalty scale across designs.

## Complexity and evaluation boundaries

For n samples and p features, each dense gradient evaluation costs O(np), and each group prox costs O(p). PGM and FISTA use a constant number of gradient/objective operations per outer step. A restart may require one extra candidate evaluation. ADMM outer steps contain a variable number of dense gradient evaluations from L-BFGS-B. Thus outer iteration counts alone are not equal computational budgets. The implementation stores dense A and H; the shared Hessian-bound construction costs O(np^2) and a dense eigenvalue computation costs O(p^3). The additional block-metric eigendecompositions cost O(sum_g d_g^3+p^3). This dense setup is reasonable in the tested dimensional range, but not a scalable matrix-free method for very high p. The recorded solver time includes method-specific setup and per-iteration monitoring, excludes shared H setup and final certificate generation, and is measured once per case. No GPU is required. A production-scale implementation could use iterative spectral bounds, but that has not been implemented or tested.

A key limitation is that scalar group preconditioning primarily corrects differences between group scales; it cannot whiten the covariance spectrum within a group. The paired synthetic experiments isolate these two cases and show the corresponding positive and negative findings. On real standardized, correlated features, the added block metric may not help beyond restart alone. A diagnostic classification benchmark establishes behavior on real data but not wearable stress prediction. Only the genuine Verified29 experiment, when executed, can support stress-specific claims.
