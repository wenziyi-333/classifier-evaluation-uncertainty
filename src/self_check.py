"""Fast deterministic checks of core statistical and data-loading functions."""
import numpy as np
from infer_utils import wilson, mcnemar, delong_auc, paired_bootstrap, holm

lo, hi = wilson(50,100)
assert lo < .5 < hi and np.isclose(.5-lo,hi-.5)
y=np.array([0,0,0,1,1,1,1,0])
correct_a=np.array([0,0,1,0,1,0,1,0]);correct_b=np.array([0,1,0,1,0,1,1,0])
b,c,_,p,diff=mcnemar(y,correct_a,correct_b)
assert (b,c)==(2,3) and np.isclose(diff,.125) and 0<=p<=1
scores_a=np.array([.05,.11,.24,.90,.84,.78,.70,.20])
scores_b=np.array([.06,.21,.14,.81,.85,.77,.71,.16])
delta,_,_,p,_=delong_auc(y,scores_a,scores_b)
assert np.isclose(delta,0) and np.isclose(p,1)
prob_a=np.c_[1-scores_a,scores_a];prob_b=np.c_[1-scores_b,scores_b]
res=paired_bootstrap(y,correct_a,prob_a,correct_b,prob_b,'Accuracy',np.random.default_rng(1),repeats=19)
assert np.isclose(res[0],.125) and 0<=res[3]<=1
assert np.allclose(holm([.01,.04,.001]),[.02,.04,.003])
print('Core statistical checks passed')
