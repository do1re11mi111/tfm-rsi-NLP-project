"""V2 operator vocabulary: v1's four operators plus parameterised ``bins`` and ``quantile_clip``.

Design notes, because these are the decisions that a reviewer will question:

``quantile_clip``
    v1's ``clip`` already takes ``lower``/``upper``. Making a second operator
    with the same semantics would only enlarge the search space without
    enlarging the *reachable* space, so instead the v2 pool exposes three
    pre-registered windows (0.5/99.5, 1/99, 5/95) as distinct, nameable
    choices. A proposal states the window; the executor validates it against
    the registered list. Same code path as ``clip``, different admissible set.

``bins``
    Three strategies, all fitted on the training frame only:
      * ``uniform``  - equal-width edges between training min and max.
      * ``quantile`` - equal-count edges from training quantiles.
      * ``tree``     - a shallow decision tree: legacy v2 fits row indices;
                       the explicitly enabled label mode fits training labels
                       (never labels from validation/test query rows).
    The output is a single ordinal integer column, not one-hot: TabICL reads
    ordinal structure fine and one-hot would blow up the feature count under a
    four-operation budget.

The expanded pool adds missing indicators, two numeric interactions and two
encoders. Target encoding cross-fits binary labels and accepts only original
columns or unsupervised bins derived from them.
"""

from collections import Counter
from math import isfinite

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


class InvalidPipeline(ValueError):
    """A proposed configuration cannot be executed on the supplied data."""


EXCLUDED = {
    "standardize": "TabICL is scale-invariant, so this only adds noise to the pool",
    "one_hot": "feature explosion under a four-operation budget",
}

STAGES = {
    "impute": "cleaning",
    "clip": "cleaning",
    "quantile_clip": "cleaning",
    "log1p": "features",
    "ratio": "features",
    "bins": "features",
    "missing_indicator": "cleaning",
    "interaction": "features",
    "difference": "features",
    "frequency_encode": "features",
    "target_encode": "features",
}

EXTRA_OPERATOR_MANUAL = {
    "missing_indicator": 'Cleaning: {"op":"missing_indicator","column":"x","output":"x_missing"} '
                         'adds a 0/1 missing flag. Place before impute on the same source. ',
    "interaction": 'Features: {"op":"interaction","left":"x","right":"y","output":"xy"} '
                   'adds the product of two distinct numeric columns. ',
    "difference": 'Features: {"op":"difference","left":"x","right":"y","output":"x_minus_y"} '
                  'subtracts the right numeric column from the left. ',
    "frequency_encode": 'Features: {"op":"frequency_encode","column":"x","output":"x_freq"} '
                         'adds training category frequencies (unseen maps to zero). '
                         'Use a source with at most 32 distinct observed training values, e.g. a prior bins output. ',
    "target_encode": 'Features: {"op":"target_encode","column":"x","output":"x_target"} '
                      'adds cross-fitted positive class rates for binary tasks. Use an original '
                      'column or its uniform/quantile bins with at most 32 distinct observed training values. '
                      'Do not use tree bins as input. ',
}

FIELDS = {
    "impute": {"op", "column"},
    "clip": {"op", "column", "lower", "upper"},
    "quantile_clip": {"op", "column", "window"},
    "log1p": {"op", "column", "output"},
    "ratio": {"op", "numerator", "denominator", "output"},
    "bins": {"op", "column", "strategy", "count", "output"},
    "missing_indicator": {"op", "column", "output"},
    "interaction": {"op", "left", "right", "output"},
    "difference": {"op", "left", "right", "output"},
    "frequency_encode": {"op", "column", "output"},
    "target_encode": {"op", "column", "output"},
}


def window_label(window):
    try:
        return f"{window['lower']}/{window['upper']}"
    except (TypeError, KeyError):
        return ""


def registered_windows(options):
    return options["quantile_clip_windows"]


def validate_candidate(candidate, method, limit, options):
    """Validate a proposal against the v2 vocabulary and the registered knobs."""
    if not isinstance(candidate, dict):
        raise InvalidPipeline("Expected a JSON object")
    if method == "free" and candidate.keys() == {"operations"}:
        sections = [(None, candidate["operations"])]
    elif method in {"structured", "rsi"} and candidate.keys() == {"cleaning", "features"}:
        sections = [(stage, candidate[stage]) for stage in ("cleaning", "features")]
    else:
        raise InvalidPipeline("Wrong keys for the selected group")

    windows = {window_label(w) for w in registered_windows(options)}
    strategies = set(options["bins_strategies"])
    max_bins = options["bins_max_count"]

    operations = []
    counts = Counter()
    for stage, members in sections:
        if not isinstance(members, list) or len(members) > limit * (1 if stage else 2):
            raise InvalidPipeline("Invalid operation list length")
        for operation in members:
            if not isinstance(operation, dict) or not isinstance(operation.get("op"), str):
                raise InvalidPipeline("An operation must have a string 'op' field")
            name = operation["op"]
            if name not in FIELDS or operation.keys() != FIELDS[name]:
                raise InvalidPipeline(f"Invalid operation or fields for {name}")
            group = STAGES[name]
            if name in EXTRA_OPERATOR_MANUAL and name not in options.get(group, ()):
                raise InvalidPipeline(f"{name} is not enabled in this operator pool")
            if stage is not None and group != stage:
                raise InvalidPipeline(f"{name} belongs in {group}")
            counts[group] += 1
            if counts[group] > limit:
                raise InvalidPipeline(f"Too many {group} operations")

            for key in FIELDS[name] - {"op", "lower", "upper", "count", "window"}:
                if not isinstance(operation[key], str) or not operation[key].strip():
                    raise InvalidPipeline(f"{key} must be a nonempty string")

            if name == "clip":
                lower, upper = operation["lower"], operation["upper"]
                if (type(lower) not in (int, float) or type(upper) not in (int, float)
                        or not isfinite(lower) or not isfinite(upper)
                        or not 0 <= lower < upper <= 1):
                    raise InvalidPipeline("Clip quantiles must satisfy 0 <= lower < upper <= 1")
            elif name == "quantile_clip":
                window = operation["window"]
                if not isinstance(window, dict) or set(window) != {"lower", "upper"}:
                    raise InvalidPipeline(
                        'quantile_clip needs {"window": {"lower": ..., "upper": ...}}')
                if (any(type(window[key]) not in (int, float) or not isfinite(window[key])
                        for key in ("lower", "upper"))
                        or window_label(window) not in windows):
                    raise InvalidPipeline(
                        f"quantile_clip window must be one of {sorted(windows)}")
            elif name == "bins":
                if not isinstance(operation["strategy"], str) or operation["strategy"] not in strategies:
                    raise InvalidPipeline(
                        f"bins strategy must be one of {sorted(strategies)}")
                count = operation["count"]
                if type(count) is not int or not 2 <= count <= max_bins:
                    raise InvalidPipeline(f"bins count must be an integer in 2..{max_bins}")
            elif name in {"interaction", "difference"} and operation["left"] == operation["right"]:
                raise InvalidPipeline(f"{name} requires distinct columns")
            operations.append(operation)
    return operations


def numeric(column):
    return is_numeric_dtype(column.dtype) and not is_bool_dtype(column.dtype)


def numeric_values(frame, column):
    if not numeric(frame[column]):
        raise InvalidPipeline(f"A numeric column is required: {column}")
    values = frame[column].to_numpy(dtype=float, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def _clip_bounds(train_values, lower, upper):
    observed = train_values[np.isfinite(train_values)]
    if not observed.size:
        raise InvalidPipeline("No finite training values to clip")
    return np.quantile(observed, [lower, upper])


def _bin_edges(train, column, strategy, count, min_samples_leaf,
               y_fit=None, tree_bins_target="row_index"):
    values = numeric_values(train, column)
    observed = values[np.isfinite(values)]
    if observed.size < count:
        raise InvalidPipeline(f"Not enough finite values to bin into {count} parts: {column}")
    if strategy == "uniform":
        edges = np.linspace(observed.min(), observed.max(), count + 1)
    elif strategy == "quantile":
        edges = np.quantile(observed, np.linspace(0, 1, count + 1))
    else:
        from sklearn.tree import DecisionTreeRegressor

        tree = DecisionTreeRegressor(max_leaf_nodes=count,
                                     min_samples_leaf=max(1, int(min_samples_leaf)),
                                     random_state=0)
        finite = np.isfinite(values)
        if not finite.any():
            raise InvalidPipeline(f"No finite training values to bin: {column}")
        # Legacy v2 (no option) fitted row indices. Preserve that result exactly
        # for already frozen searches; the new, explicitly configured label mode
        # fits only training labels and never inspects query labels or rows.
        if tree_bins_target == "label":
            if y_fit is None:
                raise InvalidPipeline("Label-based tree binning requires training labels")
            try:
                labels = np.asarray(y_fit, dtype=float)
            except (TypeError, ValueError) as exc:
                raise InvalidPipeline("Training labels must be numeric for tree binning") from exc
            if labels.shape != values.shape or not np.isfinite(labels).all():
                raise InvalidPipeline("Training labels must match fit rows and be finite")
            targets = labels[finite]
        elif tree_bins_target == "row_index":
            targets = np.arange(finite.sum(), dtype=float)
        else:
            raise InvalidPipeline("Unknown tree bin target mode")
        tree.fit(values[finite].reshape(-1, 1), targets)
        edges = np.unique(tree.tree_.threshold[tree.tree_.threshold != -2])
    edges = np.unique(edges[np.isfinite(edges)])
    if strategy == "tree" and tree_bins_target == "label" and edges.size:
        # Tree thresholds are internal boundaries. Unlike uniform/quantile
        # endpoints, all thresholds must remain after opening the outer bins.
        return np.concatenate(([-np.inf], edges, [np.inf]))
    if edges.size < 2:
        raise InvalidPipeline(f"Binning produced fewer than two edges: {column}")
    # Open the outer edges so query values outside the training range still land in a bin.
    edges = edges.copy()
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _categories(frame, column):
    if numeric(frame[column]):
        return pd.Series(numeric_values(frame, column), index=frame.index)
    values = frame[column].astype("object")
    return values.where(values.notna(), np.nan)


def _encode_category(name, train, query, column, output, y_fit):
    fit = _categories(train, column)
    hold = _categories(query, column)
    if fit.nunique(dropna=True) > 32:
        raise InvalidPipeline(f"{name} requires at most 32 observed categories: {column}")
    if name == "frequency_encode":
        frequencies = fit.value_counts(normalize=True, dropna=False)
        train[output] = fit.map(frequencies).fillna(0.0)
        query[output] = hold.map(frequencies).fillna(0.0)
        return

    from sklearn.preprocessing import TargetEncoder

    labels = np.asarray(y_fit)
    if labels.shape != (len(train),) or not np.isin(labels, [0, 1]).all():
        raise InvalidPipeline("target_encode requires binary training labels")
    folds = min(5, int(np.bincount(labels.astype(int), minlength=2).min()))
    if folds < 2:
        raise InvalidPipeline("target_encode requires at least two examples per training class")
    encoder = TargetEncoder(target_type="binary", smooth=20.0, cv=folds,
                            shuffle=True, random_state=0)
    train[output] = encoder.fit_transform(fit.to_frame(), labels).ravel()
    query[output] = encoder.transform(hold.to_frame()).ravel()


def execute(operations, X_fit, X_query, options=None, y_fit=None):
    """Fit each transformation using only the current training frame."""
    if not operations:
        return X_fit, X_query
    options = options or {}
    min_leaf = options.get("tree_bins_min_samples_leaf", 20)
    train, query = X_fit.copy(), X_query.copy()
    target_encode_sources = set(X_fit.columns)
    for operation in operations:
        name = operation["op"]
        if name == "ratio":
            names = (operation["numerator"], operation["denominator"])
        elif name in {"interaction", "difference"}:
            names = (operation["left"], operation["right"])
        else:
            names = (operation["column"],)
        if any(column not in train.columns for column in names):
            raise InvalidPipeline(f"Unknown operand in {names}")
        output = operation.get("output")
        if output is not None and output in train.columns:
            raise InvalidPipeline(f"A feature output cannot overwrite {output}")
        column = names[0]

        if name == "impute":
            if numeric(train[column]):
                fit = numeric_values(train, column)
                observed = fit[np.isfinite(fit)]
                value = float(np.median(observed)) if observed.size else 0.0
                for frame in (train, query):
                    values = numeric_values(frame, column)
                    frame[column] = np.where(np.isnan(values), value, values)
            else:
                modes = train[column].astype("object").mode(dropna=True)
                value = modes.iloc[0] if not modes.empty else "__missing__"
                for frame in (train, query):
                    frame[column] = frame[column].astype("object").fillna(value)
        elif name == "missing_indicator":
            for frame in (train, query):
                values = frame[column]
                missing = (np.isnan(numeric_values(frame, column)) if numeric(values)
                           else values.isna())
                frame[output] = missing.astype("int8")
        elif name in {"interaction", "difference"}:
            combine = np.multiply if name == "interaction" else np.subtract
            for frame in (train, query):
                with np.errstate(over="ignore", invalid="ignore"):
                    values = combine(numeric_values(frame, column), numeric_values(frame, names[1]))
                values[~np.isfinite(values)] = np.nan
                frame[output] = values
        elif name in {"frequency_encode", "target_encode"}:
            if name == "target_encode" and column not in target_encode_sources:
                raise InvalidPipeline("target_encode requires an original column or its unsupervised bins")
            _encode_category(name, train, query, column, output, y_fit)
        elif name in {"clip", "quantile_clip"}:
            if name == "clip":
                lower, upper = operation["lower"], operation["upper"]
            else:
                window = operation["window"]
                lower, upper = window["lower"], window["upper"]
            bounds = _clip_bounds(numeric_values(train, column), lower, upper)
            for frame in (train, query):
                frame[column] = np.clip(numeric_values(frame, column), *bounds)
        elif name == "log1p":
            for frame in (train, query):
                values = numeric_values(frame, column)
                frame[output] = np.sign(values) * np.log1p(np.abs(values))
        elif name == "ratio":
            for frame in (train, query):
                top = numeric_values(frame, column)
                bottom = numeric_values(frame, names[1])
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    ratio = np.divide(top, bottom, out=np.full_like(top, np.nan),
                                      where=np.abs(bottom) > 1e-12)
                ratio[~np.isfinite(ratio)] = np.nan
                frame[output] = ratio
        elif name == "bins":
            edges = _bin_edges(train, column, operation["strategy"], operation["count"],
                               min_leaf, y_fit=y_fit,
                               tree_bins_target=options.get("tree_bins_target", "row_index"))
            for frame in (train, query):
                values = numeric_values(frame, column)
                codes = np.digitize(values, edges[1:-1], right=False).astype(float)
                codes[~np.isfinite(values)] = np.nan
                frame[output] = codes
            if operation["strategy"] != "tree" and column in target_encode_sources:
                target_encode_sources.add(output)
        else:  # pragma: no cover - guarded by validate_candidate
            raise InvalidPipeline(f"Unsupported operation {name}")
    return train, query
