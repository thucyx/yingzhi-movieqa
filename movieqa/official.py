"""Thin adapter around pinned, unmodified upstream KG2RAG code.

Only MovieQA document identity, multiple-choice output, provenance and metering are
adapted. Graph expansion, graph filtering/reranking, ordering and CompactAndRefine
are imported from the checksum-verified upstream checkout.
"""
import ast
import copy
import hashlib
import json
import sys
import threading
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from .data import read_json
from .providers import ModelError, parse_object, public_call

UPSTREAM_COMMIT="7d626c77b7af30b55aa3f960cde755b9549a0616"

def vendor_root(config):
    root=Path(config["official_vendor"])
    manifest=read_json(root/"UPSTREAM.json")
    if manifest["commit"]!=UPSTREAM_COMMIT:raise ValueError("unexpected_upstream_revision")
    for name,digest in manifest["files"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("upstream_source_changed:"+name)
    code=str(root/"code")
    if code not in sys.path:sys.path.insert(0,code)
    return root

@lru_cache(maxsize=4)
def official_qa_template(vendor):
    tree=ast.parse((Path(vendor)/"code/kg_rag_distractor.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="qa_rag_template_str" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("official_qa_template_missing")

def extraction_function(config):
    root=vendor_root(config)
    tree=ast.parse((root/"code/preprocess/hotpot_extraction.py").read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="extract_triplets")
    namespace={}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(root/"code/preprocess/hotpot_extraction.py"),"exec"),namespace)
    return namespace["extract_triplets"]

def metered_ollama(config,client,role,records,json_mode=False,max_calls=None,response_schema=None):
    from llama_index.llms.ollama import Ollama
    from pydantic import PrivateAttr
    class MeteredOllama(Ollama):
        _budget_client:object=PrivateAttr()
        _records:object=PrivateAttr()
        _role:str=PrivateAttr()
        _limit:int=PrivateAttr()
        _reading_limit:object=PrivateAttr()
        _response_schema:object=PrivateAttr()
        def chat(self,messages,**kwargs):
            if self._reading_limit is not None and len(self._records)>=self._reading_limit:
                raise ModelError('reading_call_limit_exceeded')
            parent=super(MeteredOllama,self)
            if self._response_schema is not None:kwargs.setdefault('format',self._response_schema)
            request_messages=[{'role':m.role.value,'content':m.content or ''} for m in messages]
            record,response=self._budget_client.record_native(request_messages,lambda:parent.chat(messages,**kwargs),self._role,self._limit,response_format=kwargs.get('format','json' if self.json_mode else None))
            self._records.append(public_call(record))
            # Upstream extraction parses the text returned by Ollama, including
            # a length-bounded response. Preserve that behavior only for graph
            # extraction; answer generation must still reject truncated JSON.
            bounded_graph=self._role=='graph' and record.get('error')=='output_truncated' and response is not None
            if record["status"]!="complete" and not bounded_graph:raise ModelError(record.get("error","native_generation_failed"))
            return response
    settings=config["providers"]["local"]
    limit=config.get("graph_max_tokens",1024) if role=="graph" else settings.get("max_tokens",1024)
    llm=MeteredOllama(model="llama3:8b",base_url=config["ollama_url"],request_timeout=200,
                      temperature=settings.get("temperature",0.75),context_window=config.get("llama_context_window",8192),
                      additional_kwargs={"num_predict":limit,"seed":config.get("generation_seed",20261210)},json_mode=json_mode)
    llm._budget_client, llm._records, llm._role, llm._limit=client,records,role,limit
    llm._reading_limit=max_calls
    llm._response_schema=response_schema
    return llm

@lru_cache(maxsize=4)
def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path,local_files_only=True)

def synthesize_answer(config,client,payload,evidence,role,method):
    from llama_index.core import PromptTemplate
    from llama_index.core.response_synthesizers import ResponseMode
    from .pipeline import ANSWER_CONTRACT
    root=vendor_root(config)
    from util.kg_response_synthesizer import get_response_synthesizer
    from util.prompt_helper import KGPromptHelper
    calls=[]
    options=payload.get('options',[])
    schema={'type':'object','properties':{
        'answer_index':{'type':'integer','enum':list(range(len(options)))} if options else {'type':'null'},
        'answer':{'type':'string','minLength':1},'citations':{'type':'array','items':{'type':'string'}},
        'confidence':{'type':'number','minimum':0,'maximum':1},'insufficient_evidence':{'type':'boolean'}},
        'required':['answer_index','answer','citations','confidence','insufficient_evidence'],'additionalProperties':False}
    llm=metered_ollama(config,client,role,calls,json_mode=True,max_calls=config.get('max_answer_reading_calls',8) if method=='full_context' else 1,response_schema=schema)
    tokenizer=load_tokenizer(config["llama_tokenizer_dir"])
    # Reserve native chat framing in addition to the generated answer.
    helper=KGPromptHelper(context_window=config.get("llama_context_window",8192)-256,
                          num_output=config["providers"]["local"].get("max_tokens",1024),
                          tokenizer=lambda s:tokenizer.encode(s,add_special_tokens=False))
    query=json.dumps(payload,ensure_ascii=False)+"\n"+ANSWER_CONTRACT
    if method=="closed_book":query+="\nNo plot documents are provided. Use pretrained knowledge and return an empty citations list."
    texts=["["+c["id"]+"] "+c.get("text_for_prompt",c["text"])+"\n" for c in evidence]
    if not texts:texts=["No background documents supplied.\n"]
    template=PromptTemplate(official_qa_template(str(root)))
    synth=get_response_synthesizer(llm=llm,prompt_helper=helper,text_qa_template=template,response_mode=ResponseMode.COMPACT)
    try:
        result=synth.get_response(query_str=query,text_chunks=texts)
        return {"status":"complete","object":parse_object(str(result)),"calls":calls,"text":str(result)}
    except Exception as exc:
        return {"status":"error","error":str(exc) if isinstance(exc,ModelError) else type(exc).__name__,"calls":calls}

class OfficialRetriever:
    def __init__(self,config):
        from llama_index.core import Settings
        from llama_index.embeddings.ollama import OllamaEmbedding
        self.config=config;vendor_root(config)
        self.root=Path(config["index_dir"])
        self.chunks=read_json(self.root/"chunks.json")
        self.by_id={c["id"]:c for c in self.chunks}
        self.by_movie=defaultdict(list)
        for c in self.chunks:self.by_movie[c["movie_id"]].append(c["id"])
        self.documents=read_json(Path(config["data_dir"])/"corpus.json")["documents"]
        self.docs_by_movie=defaultdict(list)
        order={s:i for i,s in enumerate(["mpst","wikipedia","fend16","imdb_movie_csv","imdb_noncommercial"])}
        for d in sorted(self.documents,key=lambda x:(x["movie_id"],order.get(x["source_id"],99),x["source_record_id"],x["doc_id"])):
            self.docs_by_movie[d["movie_id"]].append(d)
        self.vectors=np.load(self.root/"embeddings.npy",mmap_mode="r") if (self.root/"embeddings.npy").exists() else None
        self.graph_data=read_json(self.root/"official_graph.json") if (self.root/"official_graph.json").exists() else {}
        self.embed_model=OllamaEmbedding(model_name="mxbai-embed-large",base_url=config["ollama_url"])
        Settings.embed_model=self.embed_model
        self.indexes={};self.index_lock=threading.Lock();self.rerank_lock=threading.Lock()
        self.reranker=None
        import networkx as nx
        self.graph=nx.MultiGraph()
        for cid,triples in self.graph_data.items():
            movie=self.by_id[cid]["movie_id"]
            for h,r,t in triples:self.graph.add_edge((movie,h),(movie,t),source_id=cid,relation=r)
    def ensure_index(self,movie_id):
        from llama_index.core import VectorStoreIndex
        from llama_index.core.schema import TextNode
        with self.index_lock:
            if movie_id in self.indexes:return self.indexes[movie_id]
            if self.vectors is None:raise RuntimeError("official_embeddings_missing")
            positions={c["id"]:i for i,c in enumerate(self.chunks)}
            nodes=[TextNode(id_=cid,text=self.by_id[cid]["official_text"],embedding=np.asarray(self.vectors[positions[cid]]).tolist()) for cid in self.by_movie[movie_id]]
            index=VectorStoreIndex(nodes,embed_model=self.embed_model,show_progress=False)
            self.indexes[movie_id]=index
            return index
    def retrieve(self,query,movie_id,method="kg2rag"):
        started=time.perf_counter()
        ids=self.by_movie.get(movie_id,[])
        trace={"movie_id":movie_id,"method":method,"corpus_chunks":len(ids),"query":query,"official_commit":UPSTREAM_COMMIT}
        if method=="closed_book":
            return [],dict(trace,status="disabled",elapsed_s=time.perf_counter()-started,selected_ids=[])
        if method=="full_context":
            documents=self.docs_by_movie.get(movie_id,[])
            evidence=[{"id":d["doc_id"],"text":d["text"],"movie_id":movie_id,"title":d["title"],"kind":d["kind"],
                       "source":d["source"],"sources":[dict(d["source"],source_id=d["source_id"])],"document_full":True} for d in documents]
            return evidence,dict(trace,status="complete" if documents else "no_corpus",retrieval_backend="all_documents_fixed_order",selected_ids=[d["id"] for d in evidence],word_count=sum(len(d["text"].split()) for d in evidence),elapsed_s=time.perf_counter()-started)
        if not ids:return [],dict(trace,status="no_corpus",elapsed_s=time.perf_counter()-started)
        from llama_index.core.retrievers import VectorIndexRetriever
        from llama_index.core.schema import QueryBundle
        from util.kg_post_processor import KGRetrievePostProcessor,GraphFilterPostProcessor,NaivePostprocessor
        retriever=VectorIndexRetriever(index=self.ensure_index(movie_id),similarity_top_k=10)
        nodes=retriever.retrieve(query);trace["seed_ids"]=[n.node.id_ for n in nodes]
        trace["retrieval_backend"]="mxbai-embed-large/cosine/top10"
        if method=="kg2rag":
            if not self.graph_data:raise RuntimeError("official_graph_missing")
            chunks_index=defaultdict(dict);doc2kg=defaultdict(dict);ents=set()
            for cid in ids:
                c=self.by_id[cid];ent,seq=cid.split("##");ents.add(ent);chunks_index[ent][seq]=c["official_text"]
                if cid in self.graph_data:doc2kg[ent][seq]=self.graph_data[cid]
            bundle=QueryBundle(query_str=query)
            expand=KGRetrievePostProcessor(dataset="hotpotqa",ents=ents,doc2kg=dict(doc2kg),chunks_index=dict(chunks_index))
            nodes=expand.postprocess_nodes(nodes,query_bundle=bundle)
            trace["expanded_ids"]=[n.node.id_ for n in nodes]
            with self.rerank_lock:
                if self.reranker is None:
                    from FlagEmbedding import FlagReranker
                    self.reranker=FlagReranker(model_name_or_path=config_path(self.config,"reranker_dir"),device=0)
                filtering=GraphFilterPostProcessor(dataset="hotpotqa",use_tpt=False,topk=10,ents=ents,doc2kg=dict(doc2kg),chunks_index=dict(chunks_index),reranker=self.reranker)
                nodes=filtering.postprocess_nodes(nodes,query_bundle=bundle)
            nodes=NaivePostprocessor(dataset="hotpotqa").postprocess_nodes(nodes,query_bundle=bundle)
        elif method not in ("hybrid_rag","initial_rag"):
            raise ValueError("unsupported_official_method")
        evidence=[dict(self.by_id[n.node.id_],text_for_prompt=n.node.text,score=float(n.score or 0),is_seed=n.node.id_ in trace["seed_ids"]) for n in nodes]
        trace.update(selected_ids=[c["id"] for c in evidence],word_count=sum(len(c["text"].split()) for c in evidence),elapsed_s=time.perf_counter()-started,status="complete")
        return evidence,trace

def config_path(config,key):
    return str(Path(config[key]).resolve())
