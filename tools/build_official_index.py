"""Build embeddings and graphs with the official models and extraction function."""
import argparse,concurrent.futures,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from movieqa.data import read_json,write_json
from movieqa.official import extraction_function,metered_ollama
from movieqa.providers import ProviderClient,ModelError
from movieqa.batch import bounded_results

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="config_official.json")
    p.add_argument("--stage",choices=["embeddings","graph","finalize_graph"],required=True);p.add_argument("--workers",type=int,default=4)
    p.add_argument('--shard-count',type=int,default=1);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--ollama-url')
    p.add_argument("--execute",action="store_true");args=p.parse_args()
    cfg=read_json(args.config);root=Path(cfg["index_dir"]);chunks=read_json(root/"chunks.json")
    if not 0<=args.shard_index<args.shard_count:raise ValueError('invalid_graph_shard')
    if args.ollama_url:cfg=dict(cfg,ollama_url=args.ollama_url)
    print(json.dumps({"stage":args.stage,"items":len(chunks),"model":"mxbai-embed-large" if args.stage=="embeddings" else "llama3:8b","execute":args.execute}),flush=True)
    if not args.execute:return
    if not cfg["authorization"]["enabled"]:raise ModelError("run_not_authorized")
    def stopped():
        if (Path(cfg["state_dir"])/"STOP").exists() or Path(cfg["stop_file"]).exists():raise ModelError("stopped_by_user")
    def graph_path(c):return root/'graph_items'/(hashlib.sha256(c['official_text'].encode()).hexdigest()+'.json')
    def finalize_graph():
        stopped();results={}
        for c in chunks:
            row=read_json(graph_path(c))
            if row['chunk_id']!=c['id'] or row['status']!='complete':raise RuntimeError('graph_item_mismatch')
            results[c['id']]=row
        graph={cid:row['triples'] for cid,row in results.items() if row['triples']}
        write_json(root/'official_graph.json',graph)
        write_json(root/'graph_manifest.json',{'model':'llama3:8b','jobs':len(chunks),'completed_jobs':len(results),
          'triples':sum(len(v) for v in graph.values()),'implementation':'unmodified upstream extract_triplets',
          'source_ids_preserved':True,'parallel_identical_services':len(cfg.get('graph_ollama_urls',[cfg['ollama_url']]))})
    if args.stage=="embeddings":
        from llama_index.embeddings.ollama import OllamaEmbedding
        model=OllamaEmbedding(model_name="mxbai-embed-large",base_url=cfg["ollama_url"])
        dest=root/"embedding_items";dest.mkdir(exist_ok=True)
        vectors=[]
        for i,c in enumerate(chunks):
            stopped()
            path=dest/(hashlib.sha256(c["official_text"].encode()).hexdigest()+".json")
            if path.exists():v=read_json(path)
            else:
                v=model.get_text_embedding(c["official_text"]);write_json(path,v)
            vectors.append(v)
            if (i+1)%200==0:print(json.dumps({"embedded":i+1,"total":len(chunks)}),flush=True)
        matrix=np.asarray(vectors,dtype=np.float32)
        np.save(root/"embeddings.npy",matrix)
        write_json(root/"embedding_manifest.json",{"model":"mxbai-embed-large","shape":list(matrix.shape),"chunks_sha256":hashlib.sha256((root/"chunks.json").read_bytes()).hexdigest(),"implementation":"official OllamaEmbedding.get_text_embedding"})
    elif args.stage=='graph':
        client=ProviderClient(cfg);extract=extraction_function(cfg);dest=root/"graph_items";dest.mkdir(exist_ok=True)
        def one(c):
            stopped()
            path=dest/(hashlib.sha256(c["official_text"].encode()).hexdigest()+".json")
            if path.exists():return c["id"],read_json(path)
            calls=[];llm=metered_ollama(cfg,client,"graph",calls,json_mode=False)
            text=c["text"] if c["official_sequence"]==0 else c["official_text"].rstrip()
            try:
                triples=extract(llm,text)
                result={"chunk_id":c["id"],"triples":triples,"calls":calls,"status":"complete"}
            except ModelError as exc:
                if str(exc).startswith(("authorized_","provider_call_budget","role_call_budget","stopped_by_user","run_not_authorized")):raise
                raise RuntimeError("Graph generation incomplete; item remains pending") from exc
            write_json(path,result);return c["id"],result
        results={}
        shard=chunks[args.shard_index::args.shard_count]
        for cid,row in bounded_results(one,shard,max(1,min(args.workers,4))):
            results[cid]=row
            if len(results)%100==0:print(json.dumps({"graphed":len(results),"total":len(shard),'shard':args.shard_index}),flush=True)
        if args.shard_count==1:finalize_graph()
    else:finalize_graph()
    print("OFFICIAL_"+args.stage.upper()+"_COMPLETE",flush=True)
if __name__=="__main__":main()
