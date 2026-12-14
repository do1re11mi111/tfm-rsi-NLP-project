"""V2 feedback payload: a ranked table of every scored candidate.

v1 reported three things: the default score, the current best, and the previous
round's single candidate. A model reading that can only learn *which* option is
ahead, never *which kind of change* tends to help. With one proposal per round
there was also nothing to induce over: a single point has no shape.

v2 changes two things at once:

* every round submits ``per_round`` proposals, so a round is a comparable set;
* the feedback carries a compact ranked table of all scored candidates, each
  annotated with the operations it used and its delta against the default.

The annotations are derived mechanically from the operations themselves - an
operation's ``kind`` is its op name plus, for the parameterised operators, the
window or binning strategy. They describe what was tried, not why it worked, so
nothing here smuggles validation labels or test information into the prompt.
"""

from .pipeline import STAGES, window_label

MAX_TABLE_ROWS = 24
SINGLE_EDIT = "single-edit"
EDIT_COMMAND = "edit-command"


def single_operation_edit(before, after):
    """Describe a one-operation insertion, deletion or replacement, preserving order."""
    if before == after or abs(len(before) - len(after)) > 1:
        return None
    if len(before) == len(after):
        changes = [i for i, (old, new) in enumerate(zip(before, after)) if old != new]
        if len(changes) == 1:
            i = changes[0]
            old, new = before[i], after[i]
            same_op = {k: v for k, v in old.items() if k != "output"} == {
                k: v for k, v in new.items() if k != "output"}
            return {"action": "rename" if same_op else "replace", "before": old, "after": new}
        return None
    longer, shorter = (after, before) if len(after) > len(before) else (before, after)
    for i, operation in enumerate(longer):
        if longer[:i] + longer[i + 1:] == shorter:
            if longer is after:
                return {"action": "add", "after": operation}
            return {"action": "remove", "before": operation}
    return None


def operation_kind(operation):
    """A stable, human-readable label for one operation, used for the table."""
    name = operation["op"]
    if name == "quantile_clip":
        return f"quantile_clip@{window_label(operation['window'])}"
    if name == "bins":
        return f"bins:{operation['strategy']}"
    if name == "clip":
        return f"clip@{operation['lower']}/{operation['upper']}"
    return name


def operation_summary(operations):
    """Group the operation kinds by stage so the table stays one line per row."""
    stages = {"cleaning": [], "features": []}
    for operation in operations:
        stages[STAGES[operation["op"]]].append(operation_kind(operation))
    return stages


def _row(index, round_number, record, default_loss):
    row = {
        "rank_input_order": index,
        "round": round_number,
        "status": record["status"],
    }
    if record.get("candidate") is not None:
        row["candidate"] = record["candidate"]
    if record.get("operations"):
        row["operations"] = operation_summary(record["operations"])
    if "scores" in record:
        scores = record["scores"]
        row["primary"] = {"metric": scores["metric"], "value": scores["value"]}
        row["secondary"] = {"metric": scores["secondary_metric"],
                            "value": scores["secondary_value"]}
        row["loss_reduction_vs_default"] = default_loss - scores["loss"]
    if record.get("duplicate_of") is not None:
        row["duplicate_of"] = record["duplicate_of"]
    if record.get("error"):
        row["error"] = record["error"]
    return row


def ranking_table(state, max_rows=MAX_TABLE_ROWS):
    """Every scored candidate, best first, with unscored attempts appended last."""
    default_loss = state["baseline"]["scores"]["loss"]
    attempts = state["attempts"]
    scored = [row for row in attempts if row["status"] in {"evaluated", "duplicate"}]
    rest = [row for row in attempts if row["status"] not in {"evaluated", "duplicate"}]
    scored.sort(key=lambda row: (row["scores"]["loss"], row["round"]))
    ordered = scored + rest
    if type(max_rows) is not int or max_rows < 0:
        raise ValueError("max_rows must be a nonnegative integer")
    truncated = max(0, len(ordered) - max_rows)
    ordered = ordered[:max_rows]

    rows = [_row(position + 1, row["round"], row, default_loss)
            for position, row in enumerate(ordered)]
    for position, row in enumerate(rows):
        row["rank"] = position + 1 if row["status"] in {"evaluated", "duplicate"} else None

    kinds = {}
    for record in attempts:
        # Summarise every scored attempt, including rows omitted from the compact
        # ranking. Duplicate attempts also count as tried when their operations
        # are available; no unscored attempt can count as an improvement.
        if record["status"] not in {"evaluated", "duplicate"}:
            continue
        operations = record.get("operations")
        if not operations:
            continue
        for stage_ops in operation_summary(operations).values():
            for kind in stage_ops:
                entry = kinds.setdefault(kind, {"tried": 0, "improved": 0})
                entry["tried"] += 1
                if record["scores"]["loss"] < default_loss:
                    entry["improved"] += 1
    return {"rows": rows,
            "omitted_rows": truncated,
            "operator_tally": dict(sorted(kinds.items()))}


def search_feedback(state, per_round, single_edit=False):
    """Build the payload sent to the model before the next round."""
    default_scores = state["baseline"]["scores"]
    best = min([state["baseline"]] + [row for row in state["attempts"]
                                      if row["status"] == "evaluated"],
               key=lambda row: row["scores"]["loss"])
    last_round = max((row["round"] for row in state["attempts"]), default=0)
    previous = [row for row in state["attempts"] if row["round"] == last_round]
    payload = {
        "default": {"scores": default_scores},
        "best": {"operations": best["operations"], "scores": best["scores"],
                 "loss_reduction_vs_default": default_scores["loss"] - best["scores"]["loss"]},
        "previous_round": {"round": last_round, "proposals_requested": per_round,
                           "results": []},
        "ranking_table": ranking_table(state),
    }
    for record in previous:
        entry = {"status": record["status"]}
        if record.get("candidate") is not None:
            entry["candidate"] = record["candidate"]
        if "scores" in record:
            entry["scores"] = record["scores"]
        if record.get("duplicate_of") is not None:
            entry["duplicate_of"] = record["duplicate_of"]
        if record.get("error"):
            entry["error"] = record["error"]
        payload["previous_round"]["results"].append(entry)
    if single_edit:
        payload["single_edit"] = {
            "parent": {"slot": best["slot"], "operations": best["operations"],
                       "metric": best["scores"]["metric"], "value": best["scores"]["value"],
                       "loss": best["scores"]["loss"]},
            "local_trials": [
                {key: row[key] for key in ("slot", "parent_slot", "edit", "status", "error",
                                          "loss_reduction_vs_parent", "metric_change_vs_parent")
                 if key in row}
                for row in state["attempts"] if row.get("search_role") == "local"
            ],
        }
    return payload
