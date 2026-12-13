"""V2 scoring: the v1 primary metric is preserved and one secondary metric is added.

The primary metric is what the search minimises, so v2 and v1 select on exactly
the same scale and the two generations stay comparable. The secondary metric is
recorded only; it is never used to rank proposals inside a run. It exists so a
reviewer can see whether a candidate that wins on the primary metric also wins
on a metric that saturates differently. That matters because ROC-AUC near 1.0
and log-loss on an easy multiclass task both hide real differences, which is
precisely the failure mode the holdout run exposed.
"""

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, log_loss, mean_absolute_error,
                             roc_auc_score, root_mean_squared_error)

# Metrics whose larger value is better, mapped to the loss each one implies.
# ``roc_auc`` maps to ``1 - value`` exactly as v1 did, so a v2 loss is directly
# comparable with a frozen v1 loss. Using a bare negation would keep the
# ordering but shift every v1-versus-v2 comparison by one.
LOSS_FROM_VALUE = {
    "roc_auc": lambda value: 1.0 - value,
    "accuracy": lambda value: 1.0 - value,
    "macro_f1": lambda value: 1.0 - value,
}


def to_loss(metric, value):
    return LOSS_FROM_VALUE[metric](value) if metric in LOSS_FROM_VALUE else value


def _probabilities(prediction, class_count, y):
    if prediction.shape != (len(y), class_count):
        raise ValueError("Wrong classification prediction shape")
    if (prediction < 0).any() or (prediction > 1).any() or not np.allclose(
            prediction.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid class probabilities")
    values = np.clip(prediction, 1e-7, 1 - 1e-7)
    return values / values.sum(axis=1, keepdims=True)


def score(task_type, y, predictions, class_count, primary, secondary):
    """Return primary/secondary values plus every diagnostic metric we compute.

    ``value`` and ``loss`` always refer to the primary metric so that callers
    written against v1 keep working unchanged.
    """
    prediction = np.asarray(predictions, dtype=float)
    if not np.isfinite(prediction).all() or not np.isfinite(y).all():
        raise ValueError("All predictions and labels must be finite")

    if task_type == "regression":
        if prediction.shape != (len(y),):
            raise ValueError("Wrong regression prediction shape")
        rmse = float(root_mean_squared_error(y, prediction))
        mae = float(mean_absolute_error(y, prediction))
        metrics = {"rmse": rmse, "mae": mae}
    else:
        probabilities = _probabilities(prediction, class_count, y)
        labels = np.arange(class_count)
        loss = float(log_loss(y, probabilities, labels=labels))
        predicted = prediction.argmax(axis=1)
        metrics = {
            "log_loss": loss,
            "accuracy": float(accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=labels, average="macro",
                                       zero_division=0)),
        }
        if task_type == "binary":
            metrics["roc_auc"] = float(roc_auc_score(y, prediction[:, 1]))

    if primary not in metrics:
        raise ValueError(f"Primary metric {primary} is unavailable for {task_type}")
    if secondary not in metrics:
        raise ValueError(f"Secondary metric {secondary} is unavailable for {task_type}")

    value = metrics[primary]
    result = {
        "metric": primary,
        "value": value,
        "loss": to_loss(primary, value),
        "secondary_metric": secondary,
        "secondary_value": metrics[secondary],
        "secondary_loss": to_loss(secondary, metrics[secondary]),
        "metrics": metrics,
    }
    return result
