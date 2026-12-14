"""Training-only paired fold scores and bootstrap uncertainty."""
import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder
from scripts.read_example import load_tabarena
from rsi_experiment.data import row_hash, ExperimentSplit
from .pipeline import execute
from .scoring import score, _probabilities


def training(c, task, seed):
    s = c["tabarena_split"]
    meta, data = load_tabarena(task, s["repeat"], s["fold"], s["sample"], partitions=("train",))
    X, labels = data["train"]
    if meta["task_type_id"] == 2:
        ids = list(KFold(c["folds"], shuffle=True, random_state=seed).split(X))
        info = dict(task=task, seed=seed, dataset=meta["dataset_name"], classes=[],
                    task_type="regression", train_hash=row_hash(X.index),
                    fold_hashes=[row_hash(X.index[v]) for _,v in ids])
        return ExperimentSplit(X, labels.to_numpy(dtype=float), None, None, info), ids
    enc = LabelEncoder()
    y = enc.fit_transform(labels)
    info = dict(task=task, seed=seed, dataset=meta["dataset_name"], classes=enc.classes_.tolist(),
                task_type="binary" if len(enc.classes_)==2 else "multiclass",
                train_hash=row_hash(X.index))
    if min(np.bincount(y)) < c["folds"]:
        raise ValueError("Insufficient class support for stratification")
    ids = list(StratifiedKFold(c["folds"], shuffle=True, random_state=seed).split(X, y))
    info["fold_hashes"] = [row_hash(X.index[v]) for _,v in ids]
    return ExperimentSplit(X, y, None, None, info), ids


def weights(y, seed, n):
    # Identical row multiplicities for every candidate in a given fold.
    rng = np.random.default_rng(seed)
    w = np.zeros((n,len(y)), dtype=np.int32)
    for k in np.unique(y):
        ix = np.flatnonzero(y==k)
        w[:,ix] = rng.multinomial(len(ix), np.full(len(ix),1/len(ix)), size=n)
    return w


def bootstrap_loss(y, pred, w, binary):
    if not binary:
        p = _probabilities(np.asarray(pred, dtype=float),pred.shape[1],y)
        loss = -np.log(np.clip(p[np.arange(len(y)),y],np.finfo(float).eps,1))
        return w @ loss / len(y)
    # Weighted Mann-Whitney statistic, with half credit for tied predictions.
    order = np.argsort(pred[:,1])
    starts = np.r_[0,1+np.flatnonzero(np.diff(pred[order,1]))]
    sorted_w = w[:,order]
    pos = np.add.reduceat(sorted_w*y[order],starts,axis=1)
    neg = np.add.reduceat(sorted_w*(1-y[order]),starts,axis=1)
    before = np.cumsum(neg,axis=1)-0.5*neg
    return 1-(before*pos).sum(axis=1)/(neg.sum(axis=1)*pos.sum(axis=1))


class Evaluator:
    def __init__(self,c,train,ids,model):
        self.c,self.data,self.ids,self.model = c,train,ids,model
        strata = np.zeros(len(train.y_fit), dtype=int) if train.info["task_type"]=="regression" else train.y_fit
        self.weights = [weights(strata[v], [train.info["seed"],j], c["bootstrap"])
                        for j,(_,v) in enumerate(ids)]

    def evaluate(self,ops):
        d,c = self.data,self.c
        kind=d.info["task_type"]
        losses,boots = [],[]
        for j,(u,v) in enumerate(self.ids):
            X,V=execute(ops,d.X_fit.iloc[u].copy(),d.X_fit.iloc[v].copy(),
                        c["operators"],y_fit=d.y_fit[u])
            p=np.asarray(self.model.predict(X,d.y_fit[u],V))
            y=d.y_fit[v]
            out=score(kind,y,p,len(d.info["classes"]),c["primary_metric"][kind],
                      c["secondary_metric"][kind])
            losses.append(out["loss"])
            if kind=="regression":
                boots.append(np.sqrt(self.weights[j] @ np.square(y-p.reshape(-1)) / len(y)))
            else:
                boots.append(bootstrap_loss(y,p,self.weights[j],kind=="binary"))
        return dict(losses=losses,boot=np.mean(boots,axis=0).tolist())


def compare(c, candidate, reference):
    delta=np.subtract(reference["losses"],candidate["losses"])
    boot=np.subtract(reference["boot"],candidate["boot"])
    gain=float(delta.mean())
    utility=gain-c["penalty"]*float(delta.std(ddof=1))
    threshold=max(1e-6,c["se_multiplier"]*float(boot.std(ddof=1)))
    wins=int((delta>0).sum())
    return dict(gain=gain,fold_gains=delta.tolist(),wins=wins,utility=utility,
                threshold=threshold,interval=np.quantile(boot,[.025,.975]).tolist(),
                accepted=bool(wins>len(delta)/2 and utility>threshold))
