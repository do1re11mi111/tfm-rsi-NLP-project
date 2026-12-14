"""Compile one local command without modifying the scored parent."""
from .pipeline import InvalidPipeline, STAGES


def edit_context(parent, limit):
    stages = [STAGES[op["op"]] for op in parent]
    remaining = {s: limit - stages.count(s) for s in ("cleaning", "features")}
    example = ({"action": "remove", "index": 0} if parent else
               {"action": "add", "operation": {"op": "impute", "column": "example_column"}})
    return {"remaining": remaining, "index_to_stage": stages, "example": example}


def apply_command(parent, command, limit):
    fields = {"add": {"action", "operation"}, "remove": {"action", "index"},
              "replace": {"action", "index", "operation"}}
    action = command.get("action") if isinstance(command, dict) else None
    if not isinstance(action, str) or action not in fields or set(command) != fields[action]:
        raise InvalidPipeline("Expected one add, remove or replace command with exact fields")
    ops = list(parent)
    if action != "add":
        index = command["index"]
        if type(index) is not int or not 0 <= index < len(ops):
            raise InvalidPipeline("Invalid zero-based parent index")
    if action == "remove":
        ops.pop(index)
    else:
        op = command["operation"]
        name = op.get("op") if isinstance(op, dict) else None
        if not isinstance(name, str) or name not in STAGES:
            raise InvalidPipeline("Unknown edit operation")
        stage = STAGES[name]
        if action == "replace":
            if STAGES[ops[index]["op"]] != stage:
                raise InvalidPipeline("Replace within the same stage")
            ops[index] = op
        else:
            if sum(STAGES[x["op"]] == stage for x in ops) >= limit:
                raise InvalidPipeline(f"{stage} full, replace or remove instead")
            ops.append(op)
    # The search loop still applies the original schema, dependency and edit checks.
    return {s: [op for op in ops if STAGES[op["op"]] == s] for s in ("cleaning", "features")}
