"""Two feedback rounds from frozen B. Run from the repo root: python ablation/extend.py D plan."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import run as base
from run import ROOT, HERE, check, digest, read, save
from rsi_experiment.data import load_split
from rsi_experiment.tabicl_model import TabICLModel
from rsi_experiment_v2 import llm, adaptive
from rsi_experiment_v2.commands import apply_command
from rsi_experiment_v2.feedback import single_operation_edit
from rsi_experiment_v2.pipeline import InvalidPipeline, validate_candidate
from rsi_experiment_v2.reliable import training
from diagnostics import cross_validate, errors, attribution

OUT = ROOT / "results/feedback-extension"
B_DIR = ROOT / "results/selection-ablation/B"
B_SHA = "6e8d485a1cd04cb1987ef1a3003e269d6b300ade2e36411a907724d7a832bb87"
CAP = 16384
ROUNDS = (1, 2)
SLOTS = ("r1p1","r1p2","r2p1","r2p2")


def inputs():
    data = read(HERE/"candidates.json")
    check(digest(data)==base.INPUT_SHA, "Changed input history")
    c, jobs = data["config"], data["jobs"]
    plan = base.freeze("B", jobs)
    check(plan==read(B_DIR/"selection.json"), "B selection differs")
    c.update(folds=3, budget={"max_per_stage":4})
    for stem, job in jobs.items():
        job["anchor"] = plan["jobs"][stem]["selected"]
    return c, jobs


def baseline():
    # Called only after all choices are frozen.
    refs = read(HERE/"reference_A.json")
    cache = read(B_DIR/"evaluations.json")
    check(digest(refs)==base.REF_SHA and digest(cache)==B_SHA, "Changed B baseline")
    refs.update(cache["tests"])
    return refs


def lock(path, obj):
    if path.exists():
        check(read(path)==obj, f"Inconsistent file: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path,obj)


def choose(job, records):
    start = job["anchor"]
    def loss(k):
        return mean(records[k]["losses"])
    def beats(i,j):
        return loss(i)<loss(j) and sum(x<y for x,y in zip(
            records[i]["losses"], records[j]["losses"]))>=2
    eligible = [start] + [k for k in SLOTS if k in records
                          and beats(k,start) and beats(k,"empty")]
    return min(eligible,key=loss)


def messages(c, profile, records, parent, anchor, feedback, failures, j):
    trials = []
    for slot, val in records.items():
        def compare(ref):
            delta = [x-y for x,y in zip(records[ref]["losses"],val["losses"])]
            return dict(gain=mean(delta),wins=sum(x>0 for x in delta),
                        accepted=mean(delta)>0 and sum(x>0 for x in delta)>=2)
        trials.append(dict(slot=slot,ops=val["ops"],status="evaluated",parent=anchor,
                           source="history",base=compare("empty"),relative=compare(anchor)))
        for label in ("base","relative"):
            trials[-1][label].update(threshold=0,interval=None)
    plan = dict(mode="edit",parent=parent,parents=[parent])
    msgs = adaptive.messages(c,profile,dict(rows=trials+failures),8+j,plan,named=True)
    body = json.loads(msgs[1]["content"])
    body.update(fixed_B=anchor, feedback=feedback,
                fold_losses={k:v["losses"] for k,v in records.items()})
    msgs[0]["content"] += (
        " Use the training diagnostics in feedback. Lower fold losses are better. "
        "Each new pipeline must beat fixed_B and empty in mean and at least two folds each. "
        "Edit the policy.parent, even if fixed_B differs. For an empty parent only add is valid. "
        "Do not resubmit previous pipelines or only rename columns. "
        "No rows or code in the answer.")
    msgs[1]["content"] = json.dumps(body,allow_nan=False)
    return msgs


def candidate(c, response, idx, records, parent):
    item, error = adaptive.named_item(response["content"],"edit",idx)
    if response.get("finish_reason") not in (None, "stop"):
        error = "Incomplete response"
    if error:
        raise InvalidPipeline(error)
    before = records[parent]["ops"]
    proposal = apply_command(before,item,4) if idx==1 else item
    ops = validate_candidate(proposal,"structured",4,c["operators"])
    if idx==1:
        edit = single_operation_edit(before,ops)
        if not edit or edit["action"]=="rename":
            raise InvalidPipeline("Expected one meaningful edit")
    return ops


def prepare(c, job):
    train, folds = training(c, job["task"], job["seed"])
    check(train.info==job["train"], "Training split or folds changed")
    profile = llm.describe(train,rich=True)
    return train, folds, profile


def gpu(c, job, weights):
    model = TabICLModel(c["tabicl"],job["train"]["task_type"],job["seed"],"cuda",4,weights)
    check(model.info["torch"].split("+")[0]=="2.9.1", "Expected PyTorch 2.9.1")
    return model


def search(arm,c,stem,job,work,weights):
    path = work/(stem+".json")
    identity = dict(arm=arm,model=llm.MODEL,effort="high",cap=CAP,job=digest(job),version=1)
    state = read(path) if path.exists() else dict(identity=identity,rounds=[],complete=False)
    check(state["identity"]==identity, f"Resume mismatch {stem}")
    if state["complete"]:
        return
    train,folds,profile = prepare(c,job)
    model = gpu(c,job,weights)
    check(state.setdefault("runtime",model.info)==model.info, "Runtime changed")
    records = dict(job["records"])
    cache = {digest(v["ops"]):v["losses"] for v in records.values()}
    predictions = {}
    failures = []

    def cv(ops,need_pred=False):
        key = digest(ops)
        if key not in cache or (need_pred and key not in predictions):
            loss,pred = cross_validate(c,train,folds,model,ops)
            cache.setdefault(key,loss)
            predictions[key] = pred
        return cache[key]

    for j in ROUNDS:
        parent = choose(job,records)
        if len(state["rounds"])<j:
            print(stem,arm,"round",j,"parent",parent,flush=True)
            ops = records[parent]["ops"]
            if arm=="D":
                cv(ops,True)
                feedback = errors(train,folds,predictions[digest(ops)])
            elif arm=="E":
                feedback = attribution(parent,records,cv)
            else:
                feedback = {}
            msgs = messages(c,profile,records,parent,job["anchor"],feedback,failures,j)
            response = llm.propose(llm.get_api_key(),msgs,CAP,effort="high")
            state["rounds"].append(dict(parent=parent,feedback=feedback,prompt_sha=digest(msgs),
                                        response=response,rows=[]))
            save(path,state)
        log = state["rounds"][j-1]
        check(log["parent"]==parent,"Parent mismatch")
        for idx in (1,2):
            slot = f"r{j}p{idx}"
            if len(log["rows"])<idx:
                row = dict(slot=slot)
                try:
                    ops = candidate(c,log["response"],idx,records,parent)
                    row["ops"] = ops
                    duplicate = next((k for k,v in records.items() if v["ops"]==ops),None)
                    if duplicate:
                        row.update(status="duplicate",error="Already tested: "+duplicate)
                    else:
                        row.update(status="evaluated",losses=cv(ops))
                except InvalidPipeline as exc:
                    row.update(status="invalid",error=str(exc))
                log["rows"].append(row)
                save(path,state)
                print(" ",slot,row["status"],flush=True)
            row = log["rows"][idx-1]
            if row["status"]=="evaluated":
                records[slot] = dict(ops=row["ops"],losses=row["losses"])
                cache[digest(row["ops"])] = row["losses"]
            else:
                failures.append(row)
    state["complete"] = True
    save(path,state)


def export(state):
    check(state["complete"],"Unfinished search")
    # Keep raw provider text, prompts and per-row data out of submitted files.
    logs = []
    for item in state["rounds"]:
        log = {k:item[k] for k in ("parent","feedback","prompt_sha","rows")}
        resp = item["response"]
        log["usage"] = {k:(resp.get("usage") or {}).get(k) for k in
                        ("prompt_tokens","completion_tokens","total_tokens")}
        log["finish"] = resp.get("finish_reason")
        logs.append(log)
    return dict(identity=state["identity"],runtime=state["runtime"],rounds=logs)


def replay(c,arm,jobs,logs):
    check(logs.keys()==jobs.keys(),"Incomplete training logs")
    plan = {}
    for stem,job in jobs.items():
        entry = logs[stem]
        check(entry["identity"]==dict(arm=arm,model=llm.MODEL,effort="high",cap=CAP,
                                      job=digest(job),version=1),stem)
        records = dict(job["records"])
        check(len(entry["rounds"])==2,stem)
        for j,log in enumerate(entry["rounds"],1):
            parent = choose(job,records)
            check(log["parent"]==parent and len(log["rows"])==2,stem)
            if arm=="D":
                check("high_error_slices" in log["feedback"],stem)
            elif arm=="E":
                check("deletions" in log["feedback"],stem)
            else:
                check(log["feedback"]=={},stem)
            for idx,row in enumerate(log["rows"],1):
                key = f"r{j}p{idx}"
                check(row["slot"]==key and row["status"] in ("evaluated","duplicate","invalid"),stem)
                if row["status"]!="evaluated":
                    continue
                ops, losses = row["ops"], row["losses"]
                check(len(losses)==3 and all(math.isfinite(x) for x in losses),stem)
                check(all(ops!=v["ops"] for v in records.values()),stem)
                if idx==1:
                    edit = single_operation_edit(records[parent]["ops"],ops)
                    check(edit and edit["action"]!="rename",stem)
                records[key] = dict(ops=ops,losses=losses)
        winner = choose(job,records)
        plan[stem] = dict(start=job["anchor"],selected=winner,**records[winner])
    return plan

def score_tests(c,jobs,plan,refs,logs,path,weights):
    identity = digest(plan)
    state = read(path) if path.exists() else dict(plan_sha=identity,tests={})
    check(state["plan_sha"]==identity,"Test plan changed")
    cache = state["tests"]
    save(path,state)
    for stem,sel in plan.items():
        if sel["selected"]==sel["start"] or stem in cache:
            continue
        print("Test",stem,flush=True)
        job = jobs[stem]
        split = load_split(c,"tabarena",job["task"],job["seed"],"test")
        check(split.info==refs[stem]["split"],"Test split changed")
        model = gpu(c,job,weights)
        check(model.info==logs[stem]["runtime"],"Test runtime changed")
        scores = base.evaluate(c,split,model,sel["ops"])
        cache[stem] = dict(scores=scores,ops_sha256=digest(sel["ops"]),split=split.info,
                           model=model.info)
        save(path,state)


def verify_scores(jobs,plan,refs,logs,state):
    cache = state["tests"]
    check(state["plan_sha"]==digest(plan),"Inconsistent plan")
    check(set(cache)=={k for k,v in plan.items() if v["start"]!=v["selected"]},"Test count")
    scores = {}
    for stem,sel in plan.items():
        ref,rec = refs[stem],cache.get(stem,refs[stem])
        job = jobs[stem]
        check(ref["ops_sha256"]==digest(job["records"][job["anchor"]]["ops"]),stem)
        check(rec["split"]==ref["split"] and rec["ops_sha256"]==digest(sel["ops"]),stem)
        model = logs[stem]["runtime"]
        for key in ("device","checkpoint","sha256","tabicl","numpy","pandas","sklearn",
                    "seed","n_estimators","threads"):
            check(model[key]==ref["model"][key],f"{stem} runtime: {key}")
        if stem in cache:
            check(rec["model"]==model,stem)
        b = rec["scores"]
        check(b["metric"]==ref["scores"]["metric"] and math.isfinite(b["value"]),stem)
        check(math.isclose(b["loss"],1-b["value"] if b["metric"]=="roc_auc"
                           else b["value"],abs_tol=1e-12),stem)
        scores[stem] = b
    return scores


def report(arm,jobs,plan,refs,scores,write):
    out = OUT/arm
    rows = []
    for stem,sel in plan.items():
        job, b, result = jobs[stem],refs[stem]["scores"],scores[stem]
        rows.append(dict(task=job["task"],dataset=job["train"]["dataset"],seed=job["seed"],
                         metric=b["metric"],start=sel["start"],selected=sel["selected"],
                         B=b["value"],value=result["value"],gain=b["loss"]-result["loss"]))
    summary = []
    for task in sorted({r["task"] for r in rows}):
        g = [r for r in rows if r["task"]==task]
        summary.append(dict(task=task,dataset=g[0]["dataset"],metric=g[0]["metric"],seeds=len(g),
                            changed=sum(r["start"]!=r["selected"] for r in g),
                            **{k:mean(x[k] for x in g) for k in ("B","value","gain")}))
    for name,data in (("seeds.csv",rows),("summary.csv",summary)):
        text = base.csv_text(data)
        if write:
            (out/name).write_text(text,encoding="utf-8",newline="\n")
        check((out/name).read_text(encoding="utf-8")==text, name)
    print("Verified",arm,len(rows),"seeds,",len(summary),"tasks,",
          sum(r["changed"] for r in summary),"updates")


def combine(c,jobs):
    # Both arms compare to the same fixed B and empty. Min of winners = min of union.
    plans,logs = {},{}
    for k in ("D","E"):
        logs[k] = read(OUT/k/"trials.json")
        plans[k] = replay(c,k,jobs,logs[k])
        check(plans[k]==read(OUT/k/"selection.json"),k)
    chosen = {s:min(("D","E"),key=lambda k:mean(plans[k][s]["losses"])) for s in jobs}
    plan = {}
    for stem,k in chosen.items():
        row = dict(plans[k][stem])
        if row["start"]!=row["selected"]:
            row["selected"] = k+"_"+row["selected"]
        plan[stem] = row
    lock(OUT/"F"/"selection.json",plan)
    refs = baseline()
    results = {k:verify_scores(jobs,plans[k],refs,logs[k],read(OUT/k/"evaluations.json"))
               for k in ("D","E")}
    report("F",jobs,plan,refs,{s:results[k][s] for s,k in chosen.items()},True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm",choices=["D","E","Control","F"])
    parser.add_argument("mode",choices=["plan","check-data","run","verify","combine"])
    parser.add_argument("--weights",type=Path)
    args = parser.parse_args()
    arm,mode = args.arm,args.mode
    c,jobs = inputs()
    if arm=="F" or mode=="combine":
        if (arm,mode)!=("F","combine"):
            parser.error("Use F combine")
        combine(c,jobs)
        return
    print(arm,"54 B starts / 108 planned requests / 216 slots")
    if mode=="plan":
        return
    if mode=="check-data":
        for job in jobs.values():
            prepare(c,job)
        print("All 54 training partitions and 162 folds match")
        return
    out = OUT/arm
    if mode=="run":
        work = ROOT/"runs"/"feedback-extension"/arm
        work.mkdir(parents=True,exist_ok=True)
        lock(work/"protocol.json",dict(arm=arm,config=c,inputs=base.INPUT_SHA))
        for stem,job in jobs.items():
            search(arm,c,stem,job,work,args.weights)
        lock(out/"trials.json",{s:export(read(work/(s+".json"))) for s in jobs})
    logs = read(out/"trials.json")
    plan = replay(c,arm,jobs,logs)
    if mode=="run":
        lock(out/"selection.json",plan)
    check(plan==read(out/"selection.json"),"Plan differs")
    refs = baseline()
    path = out/"evaluations.json"
    if mode=="run":
        score_tests(c,jobs,plan,refs,logs,path,args.weights)
    scores = verify_scores(jobs,plan,refs,logs,read(path))
    report(arm,jobs,plan,refs,scores,mode=="run")


if __name__=="__main__":
    main()
