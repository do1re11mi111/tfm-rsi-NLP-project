"""Self-test with real training folds and simulated API/model. No key or GPU required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import json

import numpy as np

import extend as e
from diagnostics import drop_group, rank_error


def selftest():
    c, jobs = e.inputs()
    refs = e.baseline()
    removed, kept = drop_group([dict(output="a"),dict(left="a",output="b"),
                                dict(column="b"),dict(column="x")],0)
    assert removed==[0,1,2] and kept==[{"column":"x"}]
    assert np.allclose(rank_error(np.array([0,1,0,1]),np.array([0.,.5,.5,1.])),
                       [0.,.25,.25,0.])
    samples = {}
    for stem,job in jobs.items():
        samples.setdefault(job["train"]["task_type"],stem)
    samples["empty"] = next(k for k,v in jobs.items() if not v["records"][v["anchor"]]["ops"])
    assert len(samples)==4
    test_jobs = {s:jobs[s] for s in set(samples.values())}
    calls = []
    actual_cv = e.cross_validate

    def simulated_cv(c,train,folds,model,ops):
        losses,pred = actual_cv(c,train,folds,model,ops)
        if any(op.get("output")=="sample_flag" for op in ops):
            losses = [0.,0.,0.]
        return losses,pred

    def propose(key, msgs, cap, effort):
        assert key=="mock" and effort=="high" and cap==16384
        content = json.loads(msgs[1]["content"])
        calls.append(content)
        name = content["training_profile"]["columns"][0]["name"]
        op = dict(op="missing_indicator",column=name,output="sample_flag")
        parent = content["parents"][content["policy"]["parent"]]
        if parent:
            local = dict(action="remove",index=len(parent)-1)
        else:
            local = dict(action="add",operation=op)
        resp = dict(local_edit=local,exploration=dict(cleaning=[op],features=[]))
        return dict(content=json.dumps(resp),finish_reason="stop")

    def gpu(c,job,weights):
        model = SimpleNamespace(info=refs[f"tabarena-{job['task']}-s{job['seed']}"]["model"])
        def predict(fit,y,x):
            nc = len(job["train"]["classes"])
            if nc:
                return np.full((len(x),nc),1/nc)
            return np.full(len(x),np.mean(y))
        model.predict = predict
        return model

    (e.ROOT/"runs").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=e.ROOT/"runs") as tmp, patch.object(e,"gpu",gpu), \
            patch.object(e,"cross_validate",simulated_cv), \
            patch.object(e.llm,"propose",propose), patch.object(e.llm,"get_api_key",return_value="mock"), \
            patch.object(e,"OUT",Path(tmp)):
        for arm in ("D","E"):
            work = Path(tmp)/arm
            work.mkdir()
            logs = {}
            calls.clear()
            for stem,job in test_jobs.items():
                e.search(arm,c,stem,job,work,None)
                path = work/(stem+".json")
                state = e.read(path)
                # Simulate an interruption immediately after the second API response.
                state["complete"] = False
                state["rounds"][1]["rows"] = []
                e.save(path,state)
                e.search(arm,c,stem,job,work,None)
                logs[stem] = e.export(e.read(path))
            assert len(calls)==2*len(test_jobs)
            assert all(x["feedback"] for x in calls)
            plan = e.replay(c,arm,test_jobs,logs)
            assert any(x["selected"] != x["start"] for x in plan.values())
            e.save(work/"trials.json",logs)
            e.save(work/"selection.json",plan)
            path = work/"evaluations.json"
            e.score_tests(c,test_jobs,plan,refs,logs,path,None)
            scores = e.verify_scores(test_jobs,plan,refs,logs,e.read(path))
            e.report(arm,test_jobs,plan,refs,scores,True)
            e.report(arm,test_jobs,plan,refs,scores,False)
        e.combine(c,test_jobs)
    print("Offline smoke tests passed")


if __name__=="__main__":
    selftest()
