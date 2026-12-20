"""Adapter checks use upstream processors with deterministic fixtures; no model API calls."""
import copy,json,os,tempfile,threading,unittest
from unittest.mock import patch
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
READY=(ROOT/"vendor/KG2RAG/UPSTREAM.json").exists()
@unittest.skipUnless(READY,"Upstream code is installed only on the server data disk")
class OfficialAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from movieqa.official import vendor_root
        vendor_root({"official_vendor":str(ROOT/"vendor/KG2RAG")})
    def fixture(self):
        from movieqa.official import OfficialRetriever
        from llama_index.core import VectorStoreIndex
        from llama_index.core.schema import TextNode
        from llama_index.core.embeddings import MockEmbedding
        from FlagEmbedding import FlagReranker
        class FixtureReranker(FlagReranker):
            def __init__(self):self.calls=0;self.pool=None
            def compute_score(self,pairs,**kwargs):
                self.calls+=1;return [float("trusts" in text)+1/(i+1) for i,(_,text) in enumerate(pairs)]
        ret=OfficialRetriever.__new__(OfficialRetriever)
        ret.config={"official_vendor":str(ROOT/"vendor/KG2RAG")}
        ret.chunks=[{"id":f"Film [source]##{i}","movie_id":"film","title":"Film","text":f"Alice trusts Bob. Detail {i}.",
                     "official_text":f"Film [source]: Alice trusts Bob. Detail {i}.\n"} for i in range(12)]
        ret.by_id={c["id"]:c for c in ret.chunks};ret.by_movie={"film":list(ret.by_id)}
        ret.docs_by_movie={"film":[{"doc_id":"doc1","text":"complete plot A","title":"Film","kind":"plot","source_id":"mpst","source":{}},
                                  {"doc_id":"doc2","text":"complete plot B","title":"Film","kind":"plot","source_id":"wikipedia","source":{}}]}
        ret.graph_data={c["id"]:[["Alice","trusts","Bob"]] for c in ret.chunks}
        ret.rerank_lock=threading.Lock();ret.reranker=FixtureReranker()
        model=MockEmbedding(embed_dim=3)
        idx=VectorStoreIndex([TextNode(id_=c["id"],text=c["official_text"],embedding=[1.,1.,1.]) for c in ret.chunks],embed_model=model)
        ret.ensure_index=lambda mid:idx
        return ret
    def test_initial_retrieval_is_top10_without_graph_or_reranking(self):
        ret=self.fixture();e,t=ret.retrieve("Why Alice?","film","hybrid_rag")
        self.assertEqual(len(e),10);self.assertEqual(ret.reranker.calls,0)
        self.assertEqual([x["id"] for x in e],t["seed_ids"])
    def test_full_context_provides_every_document_without_search(self):
        ret=self.fixture()
        ret.ensure_index=lambda _:self.fail("Full-context must not query an index")
        e,t=ret.retrieve("ignored question","film","full_context")
        self.assertEqual([c["text"] for c in e],["complete plot A","complete plot B"])
        self.assertTrue(all(c["document_full"] for c in e));self.assertEqual(ret.reranker.calls,0)
    def test_adapter_equals_direct_upstream_processing(self):
        from llama_index.core.retrievers import VectorIndexRetriever
        from llama_index.core.schema import QueryBundle
        from util.kg_post_processor import KGRetrievePostProcessor,GraphFilterPostProcessor,NaivePostprocessor
        ret=self.fixture();query="Why does Alice trust Bob?";bundle=QueryBundle(query_str=query)
        nodes=VectorIndexRetriever(index=ret.ensure_index("film"),similarity_top_k=10).retrieve(query)
        ents={"Film [source]"};index={"Film [source]":{str(i):c["official_text"] for i,c in enumerate(ret.chunks)}}
        kg={"Film [source]":{str(i):ret.graph_data[c["id"]] for i,c in enumerate(ret.chunks)}}
        nodes=KGRetrievePostProcessor(dataset="hotpotqa",ents=ents,doc2kg=kg,chunks_index=index).postprocess_nodes(nodes,query_bundle=bundle)
        nodes=GraphFilterPostProcessor(dataset="hotpotqa",use_tpt=False,topk=10,ents=ents,doc2kg=kg,chunks_index=index,reranker=ret.reranker).postprocess_nodes(nodes,query_bundle=bundle)
        nodes=NaivePostprocessor(dataset="hotpotqa").postprocess_nodes(nodes,query_bundle=bundle)
        actual,_=ret.retrieve(query,"film","kg2rag")
        self.assertEqual([c["id"] for c in actual],[n.node.id_ for n in nodes])
        self.assertEqual([c["text_for_prompt"] for c in actual],[n.node.text for n in nodes])
    def test_official_extraction_function_uses_original_format_and_filter(self):
        from movieqa.official import extraction_function
        extract=extraction_function({"official_vendor":str(ROOT/"vendor/KG2RAG")})
        class Fake:
            def complete(self,prompt):
                self.prompt=prompt
                return type("Response",(),{"text":"<Alice##trusts##Bob>$$<Alice##made up##unknown>$$"})()
        llm=Fake();result=extract(llm,"Alice trusts Bob.")
        self.assertEqual(result,[["Alice","trusts","Bob"]]);self.assertIn("Scott Derrickson",llm.prompt)

    def test_native_chat_and_completion_are_both_metered_once(self):
        from movieqa.official import metered_ollama
        from movieqa.providers import ProviderClient,ModelError
        from llama_index.llms.ollama import Ollama
        from llama_index.core.llms import ChatMessage,ChatResponse
        from ollama import Message
        with tempfile.TemporaryDirectory(dir=ROOT/'runtime') as directory:
            cfg={'state_dir':directory,'ollama_url':'http://127.0.0.1:1',
                 'providers':{'local':{'model':'llama3:8b','input_per_million':0,'output_per_million':0,'currency':'CNY'}},
                 'authorization':{'enabled':True,'allowed_providers':['local'],'max_calls':2}}
            client=ProviderClient(cfg);records=[]
            response=ChatResponse(message=ChatMessage(role='assistant',content='{"answer_index":0}'),
                                  raw={'message':Message(role='assistant',content='{"answer_index":0}'),'prompt_eval_count':23,'eval_count':9,'done_reason':'stop'})
            llm=metered_ollama(cfg,client,'answerer',records,max_calls=2)
            with patch.object(Ollama,'chat',return_value=response) as native:
                self.assertEqual(llm.chat([ChatMessage(role='user',content='first')]).message.content,response.message.content)
                self.assertEqual(llm.complete('second').text,response.message.content)
                with self.assertRaisesRegex(ModelError,'reading_call_limit'):
                    llm.complete('third')
            self.assertEqual(native.call_count,2)
            self.assertEqual(len(records),2)
            self.assertEqual(sum(r['input_tokens'] for r in records),46)
            logged=json.loads((client.log_dir/(records[0]['id']+'.json')).read_text())
            self.assertEqual(logged['response']['message']['content'],'{"answer_index":0}')
            cfg['authorization']['enabled']=False
            gated=metered_ollama(cfg,client,'answerer',[])
            with patch.object(Ollama,'chat',side_effect=AssertionError('Unauthorized request')):
                with self.assertRaisesRegex(ModelError,'run_not_authorized'):gated.complete('blocked')

    def test_web_uses_new_model_and_blocks_an_unbuilt_index(self):
        from fastapi.testclient import TestClient
        from movieqa.web import create_app
        with tempfile.TemporaryDirectory(dir=ROOT/'runtime') as directory:
            cfg=json.loads((ROOT/'config_official.json').read_text())
            cfg['state_dir']=directory
            index=Path(directory)/'empty_index';index.mkdir()
            (index/'chunks.json').write_text('[]');(index/'corpus_manifest.json').write_text('{}')
            cfg['index_dir']=str(index)
            cfg['authorization']['enabled']=False
            path=Path(directory)/'config.json';path.write_text(json.dumps(cfg))
            with TestClient(create_app(path)) as client:
                status=client.get('/api/status').json()
                self.assertEqual(status['providers']['local']['model'],'llama3:8b')
                self.assertFalse(status['generation_authorized'])
                movie=client.get('/api/movies').json()[0]['id']
                cid=client.post('/api/chats',json={'movie_id':movie}).json()['id']
                self.assertEqual(client.patch('/api/chats/'+cid,json={'title':'A new discussion'}).status_code,200)
                self.assertEqual(client.get('/api/chats/'+cid).json()['title'],'A new discussion')
                with patch('movieqa.providers.ProviderClient.call',side_effect=AssertionError('Unexpected API call')):
                    self.assertEqual(client.post('/api/chats/'+cid+'/ask',json={'question':'Why?'}).status_code,409)
                self.assertEqual(client.get('/api/chats/'+cid).json()['messages'],[])
                self.assertTrue(client.delete('/api/chats/'+cid).json()['deleted'])

    def test_graph_uses_bounded_native_text_but_answers_reject_truncation(self):
        from movieqa.official import metered_ollama,extraction_function
        from movieqa.providers import ProviderClient,ModelError
        from llama_index.llms.ollama import Ollama
        from llama_index.core.llms import ChatMessage,ChatResponse
        with tempfile.TemporaryDirectory(dir=ROOT/'runtime') as directory:
            cfg={'state_dir':directory,'ollama_url':'http://127.0.0.1:1',
                 'providers':{'local':{'model':'llama3:8b','input_per_million':0,'output_per_million':0,'currency':'CNY'}},
                 'authorization':{'enabled':True,'allowed_providers':['local'],'max_calls':2}}
            client=ProviderClient(cfg);records=[]
            text='<Alice##trusts##Bob>$$<unfinished'
            response=ChatResponse(message=ChatMessage(role='assistant',content=text),raw={'prompt_eval_count':23,'eval_count':1024,'done_reason':'length'})
            graph=metered_ollama(cfg,client,'graph',records)
            extract=extraction_function({'official_vendor':str(ROOT/'vendor/KG2RAG')})
            with patch.object(Ollama,'chat',return_value=response):
                self.assertEqual(extract(graph,'Alice trusts Bob.'),[['Alice','trusts','Bob']])
                with self.assertRaisesRegex(ModelError,'output_truncated'):
                    metered_ollama(cfg,client,'answerer',[]).complete('answer')
            self.assertEqual(records[0]['finish_reason'],'length')
            self.assertEqual(records[0]['output_tokens'],1024)

    def test_feedback_bound_keeps_complete_verdict_and_filters_derived_metadata(self):
        from movieqa.pipeline import Pipeline
        from movieqa.official import load_tokenizer
        cfg=json.loads((ROOT/'config_official.json').read_text())
        tok=load_tokenizer(cfg['llama_tokenizer_dir'])
        state={'movie_title':'Film','question':'Why?','answers':['a','b'],
               'answer':{'answer_index':0,'answer':'a','citations':[],'invalid_citations':['bad']}}
        feedback='Review this evidence. '*1000
        payload=Pipeline(cfg,None,None).answer_payload(state,feedback)
        self.assertTrue(payload['verification_feedback_truncated'])
        self.assertLessEqual(len(tok.encode(payload['verification_feedback'],add_special_tokens=False)),512)
        self.assertNotIn('invalid_citations',payload['previous_answer'])
        self.assertIn('invalid_citations',state['answer'])

if __name__=="__main__":unittest.main()
