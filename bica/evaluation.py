"""Patient-level evaluation. Every threshold is fit on validation scores only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, roc_auc_score,
                             precision_recall_curve)

LABELS = list('NDGCAHMO')


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str), encoding="utf8")


def fit(y, probs, target=None):
    out = []
    for k in range(8):
        if len(np.unique(y[:, k])) != 2:
            raise ValueError(f"Validation must contain positives and negatives for {LABELS[k]}")
        pr, rc, t = precision_recall_curve(y[:, k], probs[:, k].astype(np.float64))
        pr, rc = pr[:-1], rc[:-1]
        if target is None:
            j = np.argmax(2 * pr * rc / np.maximum(pr + rc, 1e-15))
        else:
            ok = np.flatnonzero(rc >= target)
            j = ok[np.argmax(pr[ok])]
            assert (probs[y[:, k] == 1, k] >= t[j]).mean() >= target
        out.append(float(t[j]))
    return np.array(out, dtype=np.float64)


def decode(p, t):
    """Maximize the sum of log-odds margins over the 128 legal patient sets."""
    def logit(x):
        x = np.clip(x, 1e-12, 1 - 1e-12)
        return np.log(x) - np.log1p(-x)
    margins = logit(np.asarray(p, dtype=np.float64)) - logit(np.asarray(t, dtype=np.float64))
    d = margins[:, 1:]
    positive = d >= 0
    rows = np.flatnonzero(~positive.any(1))
    positive[rows, d[rows].argmax(1)] = True
    normal = margins[:, 0] > (positive * d).sum(1)
    return np.column_stack([normal, positive & ~normal[:, None]])


def patient_stats(y, p, pred):
    positives = y.sum(0)
    tp = (y * pred).sum(0)
    support = pred.sum(0)
    f = 2 * tp / np.maximum(positives + support, 1)
    multi = y.sum(1) > 1
    correct = (y == pred).all(1)
    sample = 2 * (y * pred).sum(1) / (y.sum(1) + pred.sum(1))
    return dict(n=len(y), mAP=float(average_precision_score(y, p, average='macro')),
                AUROC=float(roc_auc_score(y, p, average='macro')),
                macro_F1=float(f.mean()), micro_F1=float(f1_score(y, pred, average='micro')),
                sample_F1=float(sample.mean()), exact=float(correct.mean()),
                exact_n=int(correct.sum()), multi_exact_n=int(correct[multi].sum()),
                multi_n=int(multi.sum()), multi_F1=float(sample[multi].mean()) if multi.any() else None,
                conflicts=int((pred[:, 0] & pred[:, 1:].any(1)).sum()),
                empty=int((~pred.any(1)).sum()), normal_false_positive=int((pred[:, 0] & (y[:, 0]==0)).sum()),
                disease_tp=int(tp[1:].sum()), disease_fp=int((support-tp)[1:].sum()),
                D_tp=int(tp[1]), H_tp=int(tp[5]), H_fp=int(support[5]-tp[5]))


def frame(ids, y, p, t):
    pred = decode(p, t)
    f = pd.DataFrame({"ID": ids})
    for k,c in enumerate(LABELS):
        f['GT_'+c] = y[:,k].astype(int)
        f['Prob_'+c] = p[:,k]
        f['Threshold_'+c] = t[k]
        f['Pred_'+c] = (p[:,k] >= t[k]).astype(int)
        f['Constrained_'+c] = pred[:,k].astype(int)
    return f


def evaluate(out, val, sets):
    """Apply clean validation thresholds to all conditions including degraded images."""
    out.mkdir(parents=True, exist_ok=True)
    t = fit(val[1], val[2])
    ops = {r: fit(val[1], val[2], r) for r in (0.8,0.9)}
    summary, classes = [], []
    for split, (ids, y, p) in {"val":val, **sets}.items():
        frame(ids, y, p, t).to_csv(out / f"{split}_predictions.csv", index=False)
        for name, pred in [('raw', p >= t), ('constrained', decode(p, t))]:
            summary.append(dict(split=split, rule=name, **patient_stats(y, p, pred)))
        for rule, threshold in [('F1', t), *ops.items()]:
            pred = p >= threshold
            for k,c in enumerate(LABELS):
                tp = int((pred[:,k] * y[:,k]).sum())
                support = int(y[:,k].sum())
                fp = int(pred[:,k].sum()) - tp
                classes.append(dict(split=split, rule=rule, label=c, threshold=threshold[k],
                                    AP=average_precision_score(y[:,k],p[:,k]),
                                    support=support,tp=tp,fp=fp,fn=support-tp,
                                    precision=tp/max(tp+fp,1), recall=tp/support,
                                    f1=2*tp/(tp+fp+support)))
    pd.DataFrame(classes).to_csv(out / 'per_class_raw.csv',index=False)
    pd.DataFrame(summary).to_csv(out / 'summary.csv',index=False)
    save(out / 'thresholds.json',dict(zip(LABELS,t.tolist())))
    print(out, pd.DataFrame(summary)[["split","rule","mAP","macro_F1","exact","conflicts","H_tp"]].to_string(index=False),flush=True)
    return summary
