import math
from collections import Counter, defaultdict

import numpy as np


def role_metrics(rows):
    """Aggregate roles, not provider names: all-local agents still separate their work."""
    n=len(rows)
    groups={'planner':{'planner'},'answerer_initial':{'answerer'},'repair':{'repair'},'answerer_total':{'answerer','repair'},'verifier':{'verifier'},'system_models':None}
    result={}
    for name,roles in groups.items():
        per_question=[[c for c in row.get('calls',[]) if roles is None or c.get('role') in roles] for row in rows]
        calls=[c for group in per_question for c in group]
        elapsed=[sum(c.get('elapsed_s') or 0 for c in group) for group in per_question]
        item={'question_count':n,'questions_with_calls':sum(bool(g) for g in per_question),'calls':len(calls),'request_elapsed_s':sum(elapsed),'mean_request_s_per_question':float(np.mean(elapsed)) if n else None,'p50_request_s_per_question':float(np.median(elapsed)) if n else None,'p95_request_s_per_question':float(np.quantile(elapsed,.95)) if n else None}
        for field in ['input_tokens','output_tokens','reasoning_tokens']:
            missing=sum(c.get(field) is None for c in calls)
            known=sum(c[field] for c in calls if c.get(field) is not None)
            item[field]=None if missing else known
            item['known_'+field]=known
            item['missing_'+field+'_calls']=missing
            item['mean_'+field+'_per_question']=known/n if n and not missing else None
        result[name]=item
    return result


def summarize(rows):
    n = len(rows)
    completed = [r for r in rows if r.get("answer_status") == "valid" or r.get("status") == "complete"]
    scored = [r for r in rows if r.get("gold_index") is not None]
    correct = sum(r.get("correct") is True for r in scored)
    times = [r["elapsed_s"] for r in rows if r.get("elapsed_s") is not None]
    usages = [r.get("usage", {}) for r in rows]
    grouped = defaultdict(list)
    for r in scored:
        grouped[r["imdb_key"]].append(int(r.get("correct") is True))
    interval = None
    if grouped:
        groups = [np.array(v) for _, v in sorted(grouped.items())]
        rng = np.random.default_rng(20261210)
        samples = []
        for _ in range(2000):
            selected = rng.integers(0, len(groups), size=len(groups))
            samples.append(np.concatenate([groups[i] for i in selected]).mean())
        interval = [float(x) for x in np.quantile(samples, [.025, .975])]
    return {"n": n, "completed": len(completed), "completion_rate": len(completed) / n if n else None,
            "workflow_completed": sum(r.get("workflow_status", r.get("status")) == "complete" for r in rows),
            "revision_counts": dict(Counter(r.get("revision_count", 0) for r in rows)),
            "stop_reasons": dict(Counter(r.get("stop_reason", "unknown") for r in rows)),
            "final_abstentions": sum(bool(r.get("answer_status") == "valid" and r.get("options") and r.get("answer", {}).get("answer_index") is None) for r in rows),
            "role_metrics": role_metrics(rows),
            "initial_correct": sum(r.get('initial_answer',r.get('answer',{})).get('answer_index')==r.get('gold_index') and r.get('gold_index') is not None for r in rows),
            "correct": correct, "accuracy_all": correct / len(scored) if scored else None,
            "accuracy_completed": sum(r.get("correct") is True for r in completed) / len(completed) if completed else None,
            "accuracy_movie_cluster_bootstrap_95ci": interval,
            "latency_mean_s": float(np.mean(times)) if times else None,
            "latency_p50_s": float(np.median(times)) if times else None,
            "latency_p95_s": float(np.quantile(times, .95)) if times else None,
            **{key: sum(u.get(key, 0) or 0 for u in usages) for key in ("input_tokens", "output_tokens", "missing_usage_calls", "missing_reasoning_usage_calls")},
            "reasoning_tokens": None if any(u.get("missing_reasoning_usage_calls") for u in usages) else sum(u.get("reasoning_tokens", 0) or 0 for u in usages),
            "model_calls": sum(r.get("model_call_count", 0) for r in rows),
            "errors": dict(Counter(r.get("error", "unknown") for r in rows if r.get("status") != "complete")),
            "corpus_missing": sum(not r.get("retrieval", {}).get("corpus_chunks", 0) for r in rows),
            "citation_validity_mean": float(np.mean([r["answer"]["citation_validity"] for r in rows if r.get("answer", {}).get("citation_validity") is not None])) if any(r.get("answer", {}).get("citation_validity") is not None for r in rows) else None}


def paired_comparison(rows_a, rows_b):
    key = lambda r: (r["qid"], r.get("variant_id", "original"))
    a, b = {key(r): r for r in rows_a}, {key(r): r for r in rows_b}
    if len(a) != len(rows_a) or len(b) != len(rows_b):
        raise ValueError("Duplicate question/variant identity")
    if set(a) != set(b):
        raise ValueError("Paired comparison requires identical question IDs")
    gain = sum(not a[k].get("correct") and b[k].get("correct") is True for k in a)
    loss = sum(a[k].get("correct") is True and not b[k].get("correct") for k in a)
    m = gain + loss
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(gain, loss) + 1)) / (2 ** m)) if m else 1.0
    return {"n": len(a), "gains": gain, "losses": loss, "paired_accuracy_difference": (gain - loss) / len(a) if a else None, "mcnemar_exact_p": p, "note": "Exploratory comparison; questions within movies may be correlated."}
