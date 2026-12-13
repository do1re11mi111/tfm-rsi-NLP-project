"""Fixed-proposal selection ablation. Run from the repository root, no API key."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
SLOTS = ("r7p1", "r7p2", "r8p1", "r8p2")
EXPECTED = {"B": (28, 18), "C": (31, 21)}
INPUT_SHA = "025c07b2b294e8648417f1a468f0f38c1490c682a988e542e6127f74927d99a7"
REF_SHA = "52053347b5132fabcfe57248448f32e6da56d685f486172743e67234fdba3aef"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def select(job, policy):
    records, start = job["records"], job["start"]
    def losses(k):
        return records[k]["losses"]

    def beats(i, ref):
        a, b = losses(i), losses(ref)
        return mean(a) < mean(b) and sum(x < y for x, y in zip(a, b)) >= 2

    # Compare each proposal to the same frozen incumbent, never to a moving target.
    eligible = [start]
    for slot in SLOTS:
        if policy == "C" or (beats(slot, start) and beats(slot, "empty")):
            eligible.append(slot)
    winner = min(eligible, key=lambda k: mean(losses(k)))
    return dict(start=start, A=job["winner"], selected=winner, eligible=eligible,
                loss=mean(losses(winner)), ops_sha256=digest(records[winner]["ops"]))


def freeze(policy, jobs):
    plan = {k: select(j, policy) for k,j in jobs.items()}
    updates = sum(v["selected"] != v["start"] for v in plan.values())
    changed = sum(v["selected"] != v["A"] for v in plan.values())
    check(len(jobs)==54 and len({j["task"] for j in jobs.values()})==17, "Wrong job count")
    check((updates, changed)==EXPECTED[policy], "Unexpected selections")
    print(f"{policy}: 17 tasks / 54 pairs / 216 proposals / {updates} updates / "
          f"{changed} GPU tests / {54-changed} reused A scores")
    return dict(policy=policy, input_sha256=INPUT_SHA, jobs=plan)


def evaluate(c, split, model, ops):
    from rsi_experiment_v2.pipeline import execute
    from rsi_experiment_v2.scoring import score
    x, v = execute(ops, split.X_fit, split.X_query, c["operators"], y_fit=split.y_fit)
    pred = model.predict(x, split.y_fit, v)
    kind = split.info["task_type"]
    return score(kind, split.y_query, pred, len(split.info["classes"]),
                 c["primary_metric"][kind], c["secondary_metric"][kind])


def csv_text(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def report(policy, jobs, plan, refs, cache):
    rows = []
    for stem, job in jobs.items():
        ref, sel = refs[stem], plan[stem]
        changed = sel["selected"] != sel["A"]
        rec = cache[stem] if changed else ref
        check(ref["ops_sha256"] == digest(job["records"][sel["A"]]["ops"]), stem)
        check(rec["ops_sha256"] == sel["ops_sha256"] and rec["split"] == ref["split"], stem)
        for k in ("device","checkpoint","sha256","tabicl","numpy","pandas","sklearn","seed","n_estimators","threads"):
            check(rec["model"][k]==ref["model"][k], f"{stem}: model mismatch {k}")
        check(rec["model"]["torch"].split("+")[0]=="2.9.1", "Wrong torch version")
        a, b = ref["scores"], rec["scores"]
        check(a["metric"]==b["metric"] and math.isfinite(b["value"]), stem)
        loss = 1-b["value"] if b["metric"]=="roc_auc" else b["value"]
        check(math.isclose(loss,b["loss"],abs_tol=1e-12), stem)
        rows.append(dict(task=job["task"], dataset=ref["split"]["dataset"], seed=job["seed"],
                         metric=a["metric"], start=sel["start"], A_slot=sel["A"],
                         selected=sel["selected"], source="cuda" if changed else "reuse_A",
                         A=a["value"], **{policy:b["value"]}, gain=a["loss"]-b["loss"]))
    summary = []
    for task in sorted({r["task"] for r in rows}):
        g = [r for r in rows if r["task"]==task]
        summary.append(dict(task=task,dataset=g[0]["dataset"],metric=g[0]["metric"],seeds=len(g),
                            changed=sum(r["source"]=="cuda" for r in g),
                            **{k:mean(r[k] for r in g) for k in ("A",policy,"gain")}))
    return {"seeds.csv":csv_text(rows),"summary.csv":csv_text(summary)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policy",choices=EXPECTED)
    parser.add_argument("mode",choices=["plan","check-data","run","verify"])
    parser.add_argument("--weights",type=Path,help="Optional directory containing both pinned checkpoints")
    args = parser.parse_args()
    policy = args.policy
    data = read(HERE/"candidates.json")
    check(digest(data)==INPUT_SHA,"Candidate file changed")
    c, jobs = data["config"], data["jobs"]
    frozen = freeze(policy,jobs)
    if args.mode=="plan":
        return
    out = ROOT/"results"/"selection-ablation"/policy
    path = out/"selection.json"
    if args.mode=="run" and not path.exists():
        out.mkdir(parents=True,exist_ok=True)
        save(path,frozen)
    if args.mode!="check-data":
        check(read(path)==frozen,"Selection mismatch")
    # No test scores or test features are read before every selection is fixed.
    refs = read(HERE/"reference_A.json")
    check(digest(refs)==REF_SHA and refs.keys()==jobs.keys(),"Reference A changed")
    plan = frozen["jobs"]
    todo = [k for k,v in plan.items() if v["selected"]!=v["A"]]
    cache_path = out/"evaluations.json"
    state = dict(selection_sha256=digest(frozen), reference_sha256=REF_SHA, tests={})
    if args.mode!="check-data" and cache_path.exists():
        old = read(cache_path)
        check(all(old[k]==state[k] for k in state if k!="tests"),"Wrong checkpoint")
        state = old
    cache = state["tests"]
    if args.mode!="verify":
        from rsi_experiment.data import load_split
        from rsi_experiment.tabicl_model import TabICLModel
        from rsi_experiment_v2.pipeline import execute
        for n,stem in enumerate(todo,1):
            if stem in cache and args.mode=="run":
                continue
            job, sel = jobs[stem], plan[stem]
            ops = job["records"][sel["selected"]]["ops"]
            split = load_split(c,"tabarena",job["task"],job["seed"],"test")
            check(split.info==refs[stem]["split"], f"Split changed: {stem}")
            if args.mode=="check-data":
                execute(ops,split.X_fit,split.X_query,c["operators"],y_fit=split.y_fit)
                continue
            print(f"{n}/{len(todo)} {stem} {sel['selected']}",flush=True)
            model = TabICLModel(c["tabicl"],split.info["task_type"],job["seed"],"cuda",4,args.weights)
            scores = evaluate(c,split,model,ops)
            cache[stem] = dict(split=split.info,model=model.info,ops_sha256=digest(ops),scores=scores)
            save(cache_path,state)
        if args.mode=="check-data":
            print("Data and transformations OK")
            return
    check(set(cache)==set(todo),"Missing or extra tests")
    for name,text in report(policy,jobs,plan,refs,cache).items():
        if args.mode=="run":
            (out/name).write_text(text,encoding="utf-8",newline="\n")
        check((out/name).read_text(encoding="utf-8")==text, f"Report mismatch: {name}")
    print("Verified",policy,"54 seeds, 17 tasks",out)


if __name__=="__main__":
    main()
