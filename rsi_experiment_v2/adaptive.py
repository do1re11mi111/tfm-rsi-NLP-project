"""Diverse parents, crossovers and validation-only search control."""
import json
from collections import defaultdict
from .commands import apply_command, edit_context
from .controlled import INPUTS, prompts
from .feedback import single_operation_edit
from .pipeline import STAGES, InvalidPipeline


def features(op):
    return [op[k] for k in INPUTS if k in op]


def direction(row):
    return {(op["op"],tuple(features(op))) for op in row["ops"]}


def parents(rows):
    pool=sorted([r for r in rows if r["status"]=="evaluated" and r["base"]["accepted"]],
                key=lambda r:-r["base"]["utility"])
    chosen=[]
    for r in pool:
        if all(len(direction(r)&direction(q))/len(direction(r)|direction(q))<0.8 for q in chosen):
            chosen.append(r)
        if len(chosen)==3:
            break
    return chosen


def memory(rows):
    ops,cols,combos=defaultdict(list),defaultdict(list),defaultdict(list)
    history=[]
    for r in rows:
        item={k:r[k] for k in ("slot","status","error","parent","ops","edit","source","command") if k in r}
        if r["status"]=="evaluated":
            for label in ("base","relative"):
                item[label]={k:r[label][k] for k in ("gain","wins","threshold","accepted","interval")}
            combo=" + ".join(o["op"] for o in r["ops"])
            combos[combo].append(r["base"]["gain"])
            if "edit" in r:
                e=r["edit"]
                desc=e["action"]+" "+ " -> ".join(e[k]["op"] for k in ("before","after") if k in e)
                ops[desc].append(r["relative"]["gain"])
                for col in {v for k in ("before","after") if k in e for v in features(e[k])}:
                    cols[col].append(r["relative"]["gain"])
        history.append(item)
    def stats(group):
        return {k:[len(v),sum(x>0 for x in v),round(sum(v)/len(v),7)] for k,v in group.items()}
    return dict(trials=history,edits=stats(ops),columns_in_edits=stats(cols),combinations=stats(combos))


def plan(state,j):
    if state["arm"]=="structured" or j<=3:
        return {"mode":"independent"}
    rows=state["rows"]
    pool=parents(rows)
    if not pool:
        return {"mode":"independent","reason":"no reliable parent"}
    if j>=6 and not any(x["promoted"] for x in rows[-4:]):
        return {"mode":"independent","reason":"two stagnant rounds"}
    mode="cross" if len(pool)>1 and j in (4,6) else "edit"
    return dict(mode=mode,parents=[r["slot"] for r in pool],
                parent=pool[(j-4)%len(pool)]["slot"] if mode=="edit" else pool[0]["slot"])


def messages(c,profile,state,j,policy,named=False):
    limit=c["budget"]["max_per_stage"]
    msg=prompts(profile,None,j==1,c["operators"],limit)
    if policy["mode"]=="independent":
        return msg
    rows=state["rows"]
    bank={r["slot"]:r["ops"] for r in rows if r["slot"] in policy["parents"]}
    payload=dict(training_profile=profile,parents=bank,policy=policy,memory=memory(rows))
    system=msg[0]["content"].split(" Generate both complete pipelines")[0]
    system+=(" Use validation feedback. Positive gain is better. base compares with empty, relative "
             "with the named parent or prior incumbent. Stats are count, positive count, mean gain. "
             "Column and combination associations do not prove causality. Never repeat a pipeline. "
             "Proposal 2 is a full independent exploration with cleaning and features, try a new direction. ")
    if policy["mode"]=="cross":
        system+=('Proposal 1 must be {"take":[["slotA",0],["slotB",1]]}. Select zero-based operation '
                 'indices from at least two distinct parents using their actual slot IDs. Preserve '
                 'dependencies and output uniqueness. Combine complementary features, keep it short. '
                 'Python groups cleaning before features.')
    else:
        ops=bank[policy["parent"]]
        ctx=edit_context(ops,limit)
        ctx.pop("example")
        ctx["preferred_removals"]=[i for i,o in enumerate(ops) if len(ops)>1
            and not any("output" in o and o["output"] in features(k) for k in ops[i+1:])
            and not any(r.get("ops")==ops[:i]+ops[i+1:] for r in rows)]
        payload["edit_context"]=ctx
        system+=('Proposal 1 edits policy.parent once. Use {"action":"remove","index":0}, '
                 '{"action":"add","operation":{...}} or {"action":"replace","index":0,"operation":{...}}. '
                 'Use global zero-based indices. Prefer safe untried removals. Replace within stage.')
    if named:
        cross=policy["mode"]=="cross"
        key="crossover" if cross else "local_edit"
        example={"take":[[slot,0] for slot in list(bank)[:2]]} if cross else {
            "action":"add","operation":{"op":"log1p","column":"x","output":"x_log"}}
        shape={key:example,"exploration":{"cleaning":[],"features":[
            {"op":"ratio","numerator":"a","denominator":"b","output":"a_per_b"}]}}
        system=system.replace("Return JSON only, one object with only proposals, a two-object array.",
                              f"Return one JSON object with exactly two keys: {key} and exploration.")
        system=system.replace("Proposal 1",key).replace("Proposal 2","exploration")
        system+=(" Required output example (substitute real columns and actions): "+json.dumps(shape)+
                 " exploration must contain exactly cleaning and features arrays. Never put an "
                 "action, take, pipeline or ops wrapper in exploration. No extra keys or markdown.")
    return [dict(role="system",content=system),dict(role="user",content=json.dumps(payload))]


def named_item(content,mode,index):
    """Validate each slot independently without inventing or retrying proposals."""
    def unique(pairs):
        if len(dict(pairs))!=len(pairs):
            raise ValueError("duplicate keys")
        return dict(pairs)
    def reject(value):
        raise ValueError(value)
    try:
        obj=json.loads(content,object_pairs_hook=unique,parse_constant=reject)
    except (ValueError,TypeError):
        return None,"Invalid JSON response"
    keys=("crossover" if mode=="cross" else "local_edit","exploration")
    if not isinstance(obj,dict) or set(obj)-set(keys):
        return None,"Unexpected response keys"
    key=keys[index-1]
    if not isinstance(obj.get(key),dict):
        return None,f"Missing or malformed {key}"
    return obj[key],None


def build(item,policy,rows,limit):
    bank={r["slot"]:r["ops"] for r in rows if r["slot"] in policy["parents"]}
    if policy["mode"]=="edit":
        return apply_command(bank[policy["parent"]],item,limit)
    if set(item)!={"take"} or not isinstance(item["take"],list):
        raise InvalidPipeline("Expected take list")
    ops,used=[],set()
    for pair in item["take"]:
        if not isinstance(pair,list) or len(pair)!=2:
            raise InvalidPipeline("Invalid crossover reference")
        slot,i=pair
        if not isinstance(slot,str) or slot not in bank or type(i)!=int or not 0<=i<len(bank[slot]):
            raise InvalidPipeline("Unknown parent or index")
        op=bank[slot][i]
        if op in ops:
            raise InvalidPipeline("Repeated crossover operation")
        ops.append(op)
        used.add(slot)
    if len(used)<2:
        raise InvalidPipeline("Need at least two parents")
    return {s:[op for op in ops if STAGES[op["op"]]==s] for s in ("cleaning","features")}
