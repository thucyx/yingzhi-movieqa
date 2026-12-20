"""Aggregate v4 full Agents and explicitly reused v3 controls; never rerun or rewrite model answers."""
import collections,json,sqlite3,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from movieqa.data import read_json,write_json
from movieqa.metrics import summarize,paired_comparison

def main():
    complete=read_json(ROOT/"artifacts/official_matrix_complete_v3.json");assert complete["complete"]
    new=read_json(ROOT/"artifacts/resolved_v4_complete.json");assert new["complete"]
    rerun=set(new["runs"])
    sample=read_json(ROOT/"artifacts/eval_sample.json")["qids"]
    by_run={}
    for name in complete["runs"]:
        folder=ROOT/("artifacts/runs_v4" if name in rerun else "artifacts/runs_v3")/name
        protocol=read_json(folder/"protocol.json")
        rows=[read_json(p) for p in folder.glob("val_*.json")]
        rows.sort(key=lambda r:sample.index(r["qid"]))
        assert len(rows)==len(protocol["qids"]) and {r["qid"] for r in rows}==set(protocol["qids"])
        assert all(r["variant_id"]==protocol["variant"] for r in rows)
        by_run[name]=rows
    summaries={name:summarize(rows) for name,rows in by_run.items()}
    pairs={};matched_efficiency={};repairs={};input_robustness={};cases=[]
    for name,rows in by_run.items():
        if not name.startswith("agent"):continue
        variant=rows[0]["variant_id"]
        baseline="kg2rag_original_200" if variant=="original" else "kg2rag_contextual_40"
        baseline_rows=[r for r in by_run[baseline] if r["qid"] in set(sample[:40])]
        comparisons=[(baseline,baseline_rows)]
        if name.startswith("agent_") and not name.startswith("agent_no_rewrite_"):
            control=name.replace("agent_","agent_no_rewrite_",1)
            comparisons.append((control,by_run[control]))
        for control,control_rows in comparisons:
            key=control+"__"+name;pairs[key]=paired_comparison(control_rows,rows)
            valid_ids={r["qid"] for r in control_rows if r.get("answer_status")=="valid"} & {r["qid"] for r in rows if r.get("answer_status")=="valid"}
            matched_efficiency[key]={"n":len(valid_ids),"total_n":40,"control":summarize([r for r in control_rows if r["qid"] in valid_ids]),"agent":summarize([r for r in rows if r["qid"] in valid_ids])}
        transitions=collections.Counter()
        for r in rows:
            if not r.get("revision_count"):continue
            a=r.get("initial_answer",{}).get("answer_index")==r["gold_index"]
            b=r.get("correct") is True
            transitions[("correct" if a else "wrong")+" -> "+("correct" if b else "wrong")]+=1
        repairs[name]={"revised_questions":sum(bool(r.get("revision_count")) for r in rows),"transitions":dict(transitions),"limits_reached":sum(r.get("stop_reason")=="revision_limit_returned_answer" for r in rows)}
        if variant=="contextual":
            original=name.rsplit("_",1)[0]+"_original"
            left=[dict(r,variant_id="paired_inputs") for r in by_run[original]]
            right=[dict(r,variant_id="paired_inputs") for r in rows]
            input_robustness[name]=paired_comparison(left,right)
    for kind in ["rewrite_gain","rewrite_loss","three_revisions"]:
        found=None
        for name in sorted(by_run):
            if not name.startswith("agent_") or name.startswith("agent_no_rewrite_") or not name.endswith("_contextual"):continue
            controls={r["qid"]:r for r in by_run[name.replace("agent_","agent_no_rewrite_",1)]}
            for row in by_run[name]:
                before=controls[row["qid"]]
                match=(kind=="rewrite_gain" and row["correct"] and not before["correct"]) or (kind=="rewrite_loss" and before["correct"] and not row["correct"]) or (kind=="three_revisions" and row.get("revision_count")==3)
                if match:
                    found={"kind":kind,"run":name,**{k:row.get(k) for k in ["qid","movie_title","original_question","history","question","query","resolved_question","initial_answer","answer","verdict","revision_count","stop_reason","correct","elapsed_s","role_metrics"]},
                           "control_answer":before.get("answer"),"gold_option":row["options"][row["gold_index"]],
                           "evidence_excerpt":[{"id":c["id"],"text":c["text"][:500]} for c in row.get("evidence",[])[:2]]}
                    break
            if found:break
        if found:cases.append(found)
    base_pairs={}
    for a,b in [("closed_book","full_context"),("full_context","hybrid_rag"),("full_context","kg2rag"),("hybrid_rag","kg2rag")]:
        base_pairs[a+"__"+b]=paired_comparison(by_run[a+"_original_200"],by_run[b+"_original_200"])
    cfg=read_json(ROOT/"config_resolved_v4.json")
    with sqlite3.connect("file:"+str(Path(cfg["state_dir"])/"usage.sqlite3")+"?mode=ro",uri=True) as db:
        db.row_factory=sqlite3.Row
        usage=[dict(r) for r in db.execute("select provider,role,count(*) as calls,sum(input_tokens) as input_tokens,sum(output_tokens) as output_tokens,sum(coalesce(estimated_cost,reserved_cost,0)) as committed_cost from calls group by provider,role")]
    result={"protocol":cfg["protocol"],"complete":True,"summaries":summaries,"base_pairs":base_pairs,"paired_comparisons":pairs,
            "matched_efficiency":matched_efficiency,"input_robustness":input_robustness,"repairs":repairs,"cases":cases,"usage":usage,
            "starting_CNY":cfg["authorization"]["starting_cost_by_currency"]["CNY"],
            "model_artifacts":cfg["model_artifacts"],"corpus":read_json(Path(cfg["index_dir"])/"corpus_manifest.json"),
            "graph":read_json(Path(cfg["index_dir"])/"graph_manifest.json"),"frozen_source":read_json(ROOT/"reproduce/FROZEN_RESOLVED_V4_SOURCE.json")}
    result['run_provenance']={name:{'protocol':rows[0]['protocol'],'rerun':name in rerun,'directory':'artifacts/runs_v4' if name in rerun else 'artifacts/runs_v3'} for name,rows in by_run.items()}
    result['primary_efficiency_scope']='answerer_initial'
    initial_pairs={}
    for name,rows in by_run.items():
        if not name.startswith('agent_') or name.startswith('agent_no_rewrite_'):continue
        control=name.replace('agent_','agent_no_rewrite_',1)
        def initial(rr):
            return [dict(row,correct=row.get('initial_answer',{}).get('answer_index')==row['gold_index']) for row in rr]
        initial_pairs[control+'__'+name]=paired_comparison(initial(by_run[control]),initial(rows))
    result['initial_answer_pairs']=initial_pairs
    examples=[]
    for kind in ['repair_gain','repair_loss']:
        found=None
        for name in sorted(rerun):
            for row in by_run[name]:
                was_correct=row.get('initial_answer',{}).get('answer_index')==row['gold_index']
                if row.get('revision_count') and ((kind=='repair_gain' and not was_correct and row['correct']) or (kind=='repair_loss' and was_correct and not row['correct'])):
                    found={'kind':kind,'run':name,**{k:row.get(k) for k in ['qid','movie_title','question','resolved_question','initial_answer','answer','revision_count']},'gold_option':row['options'][row['gold_index']]}
                    break
            if found:break
        if found:examples.append(found)
    result['revision_examples']=examples
    result['previous_frozen_source']=read_json(ROOT/'reproduce/FROZEN_OFFICIAL_SOURCE.json')
    write_json(ROOT/"artifacts/report_summary_resolved_v4.json",result)
    print(json.dumps({"complete":True,"groups":len(summaries),"question_config_pairs":sum(s["n"] for s in summaries.values()),"output":"artifacts/report_summary_resolved_v4.json"}))
if __name__=="__main__":main()
