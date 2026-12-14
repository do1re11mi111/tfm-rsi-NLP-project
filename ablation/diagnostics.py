"""Diagnostics on the training partition only. Never expose row-level predictions."""
from statistics import mean
import numpy as np
from sklearn.metrics import confusion_matrix
from rsi_experiment_v2.controlled import INPUTS
from rsi_experiment_v2.pipeline import execute, numeric, numeric_values, InvalidPipeline
from rsi_experiment_v2.scoring import score


def cross_validate(config, train, folds, model, ops):
    kind = train.info["task_type"]
    classes = len(train.info["classes"])
    y = train.y_fit
    pred = np.empty(len(y) if not classes else (len(y), classes))
    losses = []
    for u, v in folds:
        fit, val = execute(ops, train.X_fit.iloc[u].copy(), train.X_fit.iloc[v].copy(),
                           config["operators"], y_fit=y[u])
        p = model.predict(fit, y[u], val)
        result = score(kind, y[v], np.asarray(p), classes, config["primary_metric"][kind],
                       config["secondary_metric"][kind])
        pred[v] = p
        losses.append(result["loss"])
    return losses, pred


def rank_error(y, p):
    """Fraction of opposite-class examples misordered, with half credit for ties."""
    out = np.empty(len(y))
    for label in (0, 1):
        mask = y == label
        ref = np.sort(p[~mask])
        rank = (np.searchsorted(ref, p[mask], "left") +
                np.searchsorted(ref, p[mask], "right")) / (2 * len(ref))
        out[mask] = 1 - rank if label else rank
    return out


def subsets(frame):
    for col, values in frame.items():
        yield col, "missing", values.isna().to_numpy()
        if numeric(values) and values.nunique() > 6:
            x = numeric_values(frame, col)
            if np.isfinite(x).any():
                lo, hi = np.nanquantile(x, [.25, .75])
                yield col, f"<= {lo:.5g}", x <= lo
                yield col, f">= {hi:.5g}", x >= hi
        else:
            for v in values.value_counts().head(4).index:
                yield col, "equals " + str(v)[:60], values.eq(v).fillna(False).to_numpy(dtype=bool)


def errors(train, folds, pred):
    y = train.y_fit
    kind = train.info["task_type"]
    info = {}
    if kind == "regression":
        residual = pred - y
        loss = residual ** 2
        info["measure"] = "squared error; positive bias means overprediction"
    elif kind == "binary":
        loss = np.empty(len(y))
        for _, v in folds:
            loss[v] = rank_error(y[v], pred[v, 1])
        info["measure"] = "within-fold misranking rate vs opposite class"
    else:
        loss = -np.log(np.clip(pred[np.arange(len(y)), y], 1e-7, 1))
        info["measure"] = "per-row log loss"
    if kind != "regression":
        predicted = pred.argmax(axis=1)
        info["classes"] = train.info["classes"]
        info["confusion_true_by_pred"] = confusion_matrix(y, predicted).tolist()
        info["loss_by_class"] = [float(loss[y == j].mean()) for j in range(pred.shape[1])]
    groups = []
    minimum = max(20, int(.05 * len(y)))
    for col, desc, mask in subsets(train.X_fit):
        n = int(mask.sum())
        if min(n, len(y)-n) < minimum or loss[mask].mean() <= loss.mean():
            continue
        g = dict(column=col, condition=desc, n=n, loss=float(loss[mask].mean()))
        if kind == "regression":
            g.update(bias=float(residual[mask].mean()))
        else:
            g["confusion_true_by_pred"] = confusion_matrix(
                y[mask], predicted[mask], labels=np.arange(pred.shape[1])).tolist()
        groups.append(g)
    info.update(overall=float(loss.mean()), high_error_slices=sorted(
        groups, key=lambda x: -x["loss"])[:6])
    return info


def drop_group(ops, index):
    """Remove a generated column and all downstream consumers; retain raw inputs."""
    removed, blocked, kept = [], set(), []
    for i, op in enumerate(ops):
        if i == index or any(op.get(k) in blocked for k in INPUTS):
            removed.append(i)
            if "output" in op:
                blocked.add(op["output"])
        else:
            kept.append(op)
    return removed, kept


def attribution(parent, records, evaluate):
    ref = parent
    if not records[parent]["ops"]:
        ref = min((k for k, v in records.items() if v["ops"]),
                  key=lambda k: mean(records[k]["losses"]), default=None)
    results = []
    if ref:
        full = records[ref]
        for i in range(len(full["ops"])):
            removed, ops = drop_group(full["ops"], i)
            row = dict(index=i, removed=removed)
            try:
                losses = evaluate(ops)
                delta = [x-y for x,y in zip(losses, full["losses"])]
                row.update(losses=losses, gain_if_removed=mean(delta)*-1,
                           wins_if_removed=sum(x < 0 for x in delta))
            except InvalidPipeline as exc:
                row["invalid"] = str(exc)
            results.append(row)
    return dict(reference=ref, parent_is_reference=parent==ref, deletions=results,
                meaning="Positive gain_if_removed favors deletion. Removed indices form one group. "
                        "If parent is empty the reference is only an alternative for diagnosis.")
