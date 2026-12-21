"""Exact Bayes risk of the public Gaussian preparation-family model.
No observations/outcomes are used to compute this curve: only known design,
prior and noise. The curve is not empirical evidence about native NNFT noise.
"""
from preparation_family import *

def main():
 sigma=.02
 Xs=np.vstack([design(HS,FT),design(HSV,FV)]);Xt=np.vstack([design(HT,FT),design(HTV,FV)]);G=design(HTE,FE)
 prior=np.diag(PRIOR);precision=np.diag(1/PRIOR);target_metric=G.T@G;den=float(np.trace(target_metric@prior))
 # Frozen lexicographic scalar position order, independent of actual labels.
 # Interleave broad control values with channel positions rather than any
 # target-informed oracle design. Report exact risk of this particular policy.
 ordered_controls=list(range(0,32,2))+list(range(1,32,2))
 order=np.array([2*c+i for c in ordered_controls for i in [0,1]])
 rows=[]
 for ns in [0,64]:
  base=precision+(Xs.T@Xs/sigma**2 if ns else 0)
  for m in [0,2,4,8,16,32,64]:
   xx=Xt[order[:m]];cov=np.linalg.inv(base+xx.T@xx/sigma**2);relMSE=float(np.trace(target_metric@cov)/den)
   rows.append(dict(source_scalar_observations=ns,target_scalar_observations=m,relative_expected_integrated_MSE=relMSE,sqrt_relative_expected_integrated_MSE=relMSE**.5,minimum_posterior_eigenvalue=float(np.linalg.eigvalsh(cov).min())))
 result=dict(scope='Exact known-prior Gaussian preparation model; structural expected-risk calculation, not native NNFT noise or generic sample-complexity theorem',observations='source64=48training+16validation, all counted; target budget scalar positions from public fixed order',risk='tr(G Covpost G.T)/tr(G Prior G.T), including unknown nonlinear preparation coefficients',noise_variance=sigma**2,feature_dimension=14,curve=rows,source_cost_not_free=True,efficiency_claim=False)
 (ROOT/'PREPARATION_ANALYTIC_RISK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
