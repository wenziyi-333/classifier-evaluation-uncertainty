"""Inference functions: all analyses reuse the same held-out sample indices."""
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, average_precision_score, cohen_kappa_score
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize


def metric(y, pred, prob, name):
    y, pred, prob = np.asarray(y), np.asarray(pred), np.asarray(prob)
    if name == 'Accuracy':
        return float(accuracy_score(y, pred))
    if name == 'Macro-F1':
        return float(f1_score(y, pred, average='macro', zero_division=0))
    if name == 'Kappa':
        return float(cohen_kappa_score(y, pred))
    if prob.shape[1] == 2:
        return float(roc_auc_score(y, prob[:, 1]) if name == 'AUC'
                     else average_precision_score(y, prob[:, 1]))
    # One-vs-rest macro average; AP is the non-interpolated average precision.
    if name == 'AUC':
        return float(roc_auc_score(y, prob, multi_class='ovr', average='macro', labels=np.arange(prob.shape[1])))
    if name == 'AP':
        binary = label_binarize(y, classes=np.arange(prob.shape[1]))
        return float(average_precision_score(binary, prob, average='macro'))
    raise ValueError(name)


def wilson(correct, n, z=1.959963984540054):
    p = correct / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z / denominator * np.sqrt(p * (1-p) / n + z*z / (4*n*n))
    return center-radius, center+radius


def stratified_indices(y, rng):
    return np.concatenate([rng.choice(np.flatnonzero(y == cls), size=(y == cls).sum(), replace=True)
                           for cls in np.unique(y)])


def metric_ci(y, pred, prob, name, rng, repeats=300):
    value = metric(y, pred, prob, name)
    if name == 'Accuracy':
        low, high = wilson(int(np.sum(y == pred)), len(y))
        return value, low, high
    samples = [metric(y[idx], pred[idx], prob[idx], name)
               for idx in (stratified_indices(y, rng) for _ in range(repeats))]
    low, high = np.quantile(samples, [.025, .975])
    return value, float(low), float(high)


def paired_bootstrap(y, pred_a, prob_a, pred_b, prob_b, name, rng, repeats=499):
    delta = metric(y, pred_b, prob_b, name) - metric(y, pred_a, prob_a, name)
    vals = np.array([metric(y[idx], pred_b[idx], prob_b[idx], name) -
                     metric(y[idx], pred_a[idx], prob_a[idx], name)
                     for idx in (stratified_indices(y, rng) for _ in range(repeats))])
    lo, hi = np.quantile(vals, [.025, .975])
    # Paired randomization test under exchangeability, separate from bootstrap CI.
    null_values = []
    for _ in range(repeats):
        switch = rng.random(len(y)) < .5
        pa = np.where(switch, pred_b, pred_a)
        pb = np.where(switch, pred_a, pred_b)
        qa = np.where(switch[:, None], prob_b, prob_a)
        qb = np.where(switch[:, None], prob_a, prob_b)
        null_values.append(metric(y,pb,qb,name) - metric(y,pa,qa,name))
    p = (1 + np.sum(np.abs(null_values) >= abs(delta)-1e-12)) / (repeats+1)
    return float(delta), float(lo), float(hi), float(p)


def mcnemar(y, pred_a, pred_b):
    b = int(np.sum((pred_a == y) & (pred_b != y)))
    c = int(np.sum((pred_a != y) & (pred_b == y)))
    discordant = b + c
    p = float(stats.binomtest(min(b,c), discordant, .5).pvalue) if discordant else 1.
    statistic = max(abs(b-c)-1, 0)**2/discordant if discordant else 0.
    return b, c, float(statistic), p, float((c-b)/len(y))


def delong_auc(y, scores_a, scores_b):
    """Paired two-sided DeLong test using midranks, tie-adjusted."""
    y = np.asarray(y)
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    if min(m,n)<2:raise ValueError('Two cases per class required for DeLong')
    components = []
    for score in (scores_a, scores_b):
        xp, xn = np.asarray(score)[pos], np.asarray(score)[~pos]
        tx, ty = stats.rankdata(xp), stats.rankdata(xn)
        tz = stats.rankdata(np.r_[xp,xn])
        v01 = (tz[:m]-tx)/n
        v10 = 1-(tz[m:]-ty)/m
        components.append((float(np.mean(v01)),v01,v10))
    auc = np.array([v[0] for v in components])
    v01 = np.array([v[1] for v in components])
    v10 = np.array([v[2] for v in components])
    covariance = np.cov(v01)/m + np.cov(v10)/n
    delta = float(auc[1]-auc[0])
    variance = float(covariance[0,0]+covariance[1,1]-2*covariance[0,1])
    if variance < -1e-12:raise ValueError('DeLong covariance is invalid')
    se = np.sqrt(max(variance, 0.))
    z = delta/se if se else (0. if abs(delta)<1e-12 else np.sign(delta)*np.inf)
    p = float(2*stats.norm.sf(abs(z)))
    return delta, delta-1.95996*se, delta+1.95996*se, p, float(z)


def holm(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(pvalues[order] * (len(pvalues) - np.arange(len(pvalues)))))
    return adjusted
