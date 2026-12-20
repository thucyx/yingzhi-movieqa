import json
import unittest
from pathlib import Path
from movieqa.pipeline import Pipeline, check_answer, context_query
from movieqa.metrics import paired_comparison

class MemoryRetriever:
    def __init__(self):self.queries=[]
    def retrieve(self,query,movie_id,method):
        self.queries.append((query,movie_id,method))
        return [{"id":"p1","text":"Alice trusts Bob."}], {"elapsed_s":0.01,"status":"complete"}

class FakeClient:
    def __init__(self,approve_after=None,bad_revision=False):
        self.roles=[];self.messages=[];self.approve_after=approve_after;self.bad_revision=bad_revision
    def call(self,provider,messages,role,max_tokens=None):
        self.roles.append(role);self.messages.append((role,json.loads(messages[-1]["content"])))
        repaired=self.roles.count("repair")
        if role=="planner":obj={"query":"Why does Alice help Bob?"}
        elif role=="verifier":
            ok=self.approve_after is not None and repaired>=self.approve_after
            obj={"support_status":"supported" if ok else "insufficient","needs_revision":not ok,"feedback":"Retain best answer; explain limited evidence."}
        else:obj={"answer_index":None if role=="repair" and self.bad_revision else 0,"answer":"She trusts Bob.","citations":["p1"],"insufficient_evidence":True}
        return dict(id=str(len(self.roles)),status="complete",object=obj,provider=provider,role=role,elapsed_s=.1,input_tokens=10,output_tokens=5,reasoning_tokens=0)

class ContextProtocolTests(unittest.TestCase):
    def test_options_explicitly_label_the_zero_based_choice(self):
        p=Pipeline({},None,None).answer_payload({'movie_title':'Film','question':'Who?','answers':['Earl','Quince','Greco','Jessup','Bobby']})
        self.assertEqual(p['options'][2],{'answer_index':2,'text':'Greco'})
        self.assertNotIn('correct_index',p)
    def run_case(self,client,method="agent"):
        retriever=MemoryRetriever()
        roles={"planner":"local","answerer":"local","verifier":"local"}
        history=[{"role":"user","content":"I mean Alice helping Bob."}]
        result=Pipeline({"roles":roles,"max_revisions":3},retriever,client).run("Why does she help him?","m","Movie",["trust","fear","money","duty","hate"],method,history=history)
        return result,retriever,history
    def test_supported_initial_stops(self):
        r,_,_=self.run_case(FakeClient(approve_after=0))
        self.assertEqual(r["model_call_count"],3);self.assertEqual(r["revision_count"],0)
    def test_one_repair_then_recheck(self):
        r,_,_=self.run_case(FakeClient(approve_after=1))
        self.assertEqual(r["model_call_count"],5);self.assertEqual(r["stop_reason"],"supported")
    def test_insufficient_after_three_still_returns_answer(self):
        r,_,_=self.run_case(FakeClient())
        self.assertEqual(r["model_call_count"],9);self.assertEqual(r["revision_count"],3)
        self.assertEqual(r["answer"]["answer_index"],0);self.assertEqual(len(r["verification_history"]),4)
        self.assertEqual(r["stop_reason"],"revision_limit_returned_answer")
    def test_bad_revision_never_erases_valid_initial(self):
        r,_,_=self.run_case(FakeClient(bad_revision=True))
        self.assertEqual(r["answer"]["answer_index"],0);self.assertEqual(r["answer_status"],"valid")
        self.assertEqual(r["workflow_status"],"incomplete");self.assertEqual(r["status"],"partial")
    def test_history_and_previous_answer_are_visible_where_required(self):
        client=FakeClient(approve_after=1);r,_,history=self.run_case(client)
        for role,p in client.messages:
            self.assertNotIn("correct_index",p)
            if role in ("planner","verifier"):self.assertEqual(p["conversation"],history)
            if role in ("answerer","repair"):
                self.assertEqual(p["conversation"],[])
                self.assertEqual(p["question"],"Why does Alice help Bob?")
            if role=="repair":self.assertEqual(p["previous_answer"],r["initial_answer"])
        self.assertEqual(r['resolved_question'],r['query'])
    def test_first_answer_metrics_exclude_all_repairs(self):
        r,_,_=self.run_case(FakeClient())
        metrics=r['role_metrics']
        self.assertEqual(metrics['answerer_initial']['calls'],1)
        self.assertEqual(metrics['answerer_initial']['input_tokens'],10)
        self.assertEqual(metrics['answerer_initial']['output_tokens'],5)
        self.assertEqual(metrics['repair']['calls'],3)
        self.assertEqual(metrics['system_models']['calls'],9)
        self.assertEqual(r['usage']['input_tokens'],90)
    def test_full_agent_never_falls_back_to_unresolved_input(self):
        with self.assertRaisesRegex(ValueError,'resolved_question_required'):
            Pipeline({},None,None).answer_payload({'method':'agent','movie_title':'Movie','question':'Why does she help him?'})
    def test_no_rewrite_and_graph_use_identical_context_query(self):
        c=FakeClient();r,ret,h=self.run_case(c,"agent_no_rewrite")
        _,base,_=self.run_case(FakeClient(),"kg2rag")
        self.assertEqual(ret.queries,base.queries);self.assertNotIn("planner",c.roles)
        self.assertEqual(r["model_call_count"],8)
        for role,p in c.messages:
            self.assertEqual(p['question'],'Why does she help him?')
            self.assertEqual(p['conversation'],h)
    def test_choice_null_is_invalid_but_open_null_is_valid(self):
        obj={"answer_index":None,"answer":"A plausible explanation.","citations":[]}
        with self.assertRaisesRegex(ValueError,"valid_option"):check_answer(obj,[],["a","b"])
        self.assertIsNone(check_answer(obj,[],[])["answer_index"])
    def test_pairing_cannot_mix_variants(self):
        a=[{"qid":"q","variant_id":"original","correct":True}]
        b=[{"qid":"q","variant_id":"contextual","correct":True}]
        with self.assertRaises(ValueError):paired_comparison(a,b)
        with self.assertRaises(ValueError):paired_comparison(a+a,a)
    def test_authored_manifest_has_no_scoring_fields(self):
        data=json.loads((Path(__file__).resolve().parents[1]/"benchmarks/contextual_questions.json").read_text(encoding="utf8"))
        self.assertEqual(len(data["variants"]),40)
        self.assertEqual(len({v["qid"] for v in data["variants"]}),40)
        for v in data["variants"]:
            self.assertEqual(v["variant_id"],"contextual")
            self.assertEqual(len(v["history"]),2)
            self.assertTrue(all(v["review"].values()))
            self.assertFalse({"answers","correct_index","gold_index","plot_alignment"} & set(v))

if __name__=="__main__":unittest.main()
