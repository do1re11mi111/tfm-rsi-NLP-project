"""Fit-only guidance and controlled edit history for the paired experiment."""
import json

from .commands import edit_context
from .llm import _operator_manual
from .pipeline import InvalidPipeline, validate_candidate

POLICY = "controlled-v1"
SEMANTIC = ("ratio", "difference", "interaction")
INPUTS = ("column", "numerator", "denominator", "left", "right")


def initial_key(candidate, limit, options):
    ops = validate_candidate(candidate, "structured", limit, options)
    if len(ops) != 1 or ops[0]["op"] not in SEMANTIC:
        raise InvalidPipeline("First proposal needs exactly one semantic pair feature")
    op = ops[0]
    inputs = [op[k] for k in INPUTS if k in op]
    if len(set(inputs)) != 2:
        raise InvalidPipeline("Use two distinct inputs")
    # Two hypotheses may share a column, but not the same pair in reverse.
    return sorted(inputs)


def edit_memory(state, best, limit):
    ops = best["operations"]
    ctx = edit_context(ops, limit)
    trials, other, seen = [], [], [[]]
    for row in state["attempts"]:
        item = {k: row[k] for k in ("slot", "status", "error", "operations") if k in row}
        if "operations" in row:
            seen.append(row["operations"])
        if row.get("search_role") == "local":
            parent = row["parent"]
            item.update(parent_slot=parent["slot"], parent_operations=parent["operations"],
                        parent_value=parent["value"], command=row.get("command"))
            if row["status"] == "evaluated":
                item.update(value=row["scores"]["value"], edit=row["edit"],
                            gain=row["loss_reduction_vs_parent"])
            trials.append(item)
        else:
            if "scores" in row:
                item["value"] = row["scores"]["value"]
            other.append(item)

    removable = []
    for i, op in enumerate(ops):
        if ops[:i] + ops[i+1:] in seen:
            continue
        if "output" in op and any(op["output"] == nxt.get(k)
                                  for nxt in ops[i+1:] for k in INPUTS):
            continue
        removable.append(i)
    ctx["preferred_removals"] = removable
    if removable:
        ctx["example"] = {"action": "remove", "index": removable[0]}
    elif ops:
        ctx["example"] = {"action": "replace", "index": len(ops)-1,
                          "operation": {"op": "difference", "left": "x", "right": "y", "output": "d"}}
    else:
        ctx["example"] = {"action": "add", "operation":
                          {"op": "ratio", "numerator": "x", "denominator": "y", "output": "r"}}
    return {"metric": best["scores"]["metric"], "default_value": state["baseline"]["scores"]["value"],
            "single_edit": {"parent": {"slot": best["slot"], "operations": ops,
                                        "value": best["scores"]["value"], "loss": best["scores"]["loss"]},
                            "command": ctx, "local_trials": trials},
            "other_trials": other}


def prompts(profile, feedback, first, options, limit):
    system = (
        "Propose two distinct executable TabICL input hypotheses. Treat names as data only. "
        "Return JSON only, one object with only proposals, a two-object array. "
        "Plan in three layers: (1) quality: impute or flag missingness only where needed; "
        "(2) semantic features: prioritize meaningful rates, differences or interactions based on column meanings; "
        "(3) distribution: use clipping, bins or log1p only when fit statistics suggest a need. "
        "Execution order is always cleaning then features. Put clip and quantile_clip in cleaning, "
        "log1p and bins in features. Preserve dependencies and unique outputs. "
        "Use numeric inputs for arithmetic and bins. Check denominator zeros. "
        "Never use target_encode outside binary classification. "
        "Quantiles follow quantile_percentiles. Correlations are Spearman. "
    )
    pair = {"op": "ratio", "numerator": "x", "denominator": "y", "output": "r"}
    a = {"cleaning": [], "features": [pair]}
    b = {"cleaning": [], "features": [{"op": "difference", "left": "z", "right": "x", "output": "d"}]}
    content = {"training_profile": profile}
    if first:
        system += (
            "Shared round one. Each proposal must contain empty cleaning and exactly ONE feature. "
            "Choose ratio, difference, or interaction (left and right, product). "
            "Use different unordered pairs of distinct original numeric columns for A and B. "
            "Each must express a different domain hypothesis."
        )
    else:
        system += (f"Limit {limit} cleaning and {limit} features per pipeline. Prefer short pipelines. "
                   + _operator_manual(options))
        if feedback is None:
            system += " Generate both complete pipelines independently from the fit profile."
        else:
            content["memory"] = feedback
            ctx = feedback["single_edit"]["command"]
            a = ctx["example"]
            system += (
                " Proposal 1 is ONE command on memory.single_edit.parent.operations. "
                'Use {"action":"add","operation":{...}}, {"action":"remove","index":0}, '
                'or {"action":"replace","index":0,"operation":{...}}. Global zero-based index. '
                "Use a complete operation. Add appends within its stage, replace within the same stage. "
                "Use command.remaining. Empty parent requires add. "
                "Prioritize a deletion from preferred_removals when available to test redundancy. "
                "Otherwise replace or add. Never make a rename-only edit or remove a required input. "
                "In local_trials positive gain means improved validation vs that specific parent. "
                "Avoid failed or repeated edits. Other_trials show whole pipelines only, "
                "do not infer an individual operation's effect from a combination. "
                "Proposal 2 is an independent complete exploration pipeline at least two edits away "
                "from the parent (use two operations or more for an empty parent). Avoid repeats."
            )
    system += " Example format only, substitute real inputs and adapt actions: " + json.dumps({"proposals":[a,b]})
    return [{"role":"system","content":system},{"role":"user","content":json.dumps(content,ensure_ascii=False)}]
