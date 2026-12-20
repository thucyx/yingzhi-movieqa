"""Finite official-model matrix. No calls without explicit configuration authorization."""
import argparse,hashlib,json,os,subprocess,sys,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument("--execute",action="store_true");args=p.parse_args()
    cfg=json.loads((ROOT/"config_official.json").read_text())
    plan=json.loads((ROOT/"artifacts/official_plan_v3.json").read_text())
    if not args.execute:print(json.dumps(plan,ensure_ascii=False,indent=2));return
    if not cfg["authorization"]["enabled"]:raise RuntimeError("run_not_authorized")
    frozen=json.loads((ROOT/"reproduce/FROZEN_OFFICIAL_SOURCE.json").read_text())
    archive=ROOT/"reproduce"/frozen["archive"]
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=frozen["sha256"]:raise RuntimeError("frozen_archive_changed")
    dest=ROOT/"artifacts/reproducibility/frozen_v3";dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name,digest in frozen["files"].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise RuntimeError("authored_source_changed:"+name)
            target=(dest/name).resolve()
            if not target.is_relative_to(dest.resolve()):raise ValueError("unsafe_archive_path")
            if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
            if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:raise RuntimeError("frozen_source_changed")
    env=dict(os.environ,PYTHONHASHSEED="0",CUDA_VISIBLE_DEVICES="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
             HF_HOME=str(ROOT/"runtime/hf-cache"),XDG_CACHE_HOME=str(ROOT/"runtime/cache"))
    def run(tool,extra,log):
        if Path(cfg["stop_file"]).exists() or (Path(cfg["state_dir"])/"STOP").exists():raise RuntimeError("stopped_by_user")
        with (ROOT/"logs"/log).open("ab") as stream:
            # Import lazy transformer classes once on the main thread before
            # worker threads enter tokenization or model loading.
            bootstrap="from transformers import AutoTokenizer; import runpy,sys; target=sys.argv.pop(1); runpy.run_path(target,run_name='__main__')"
            subprocess.run([sys.executable,"-u","-c",bootstrap,str(dest/"tools"/tool),"--config",str(ROOT/"config_official.json"),*extra],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    index=Path(cfg["index_dir"])
    if not (index/"embedding_manifest.json").exists():run("build_official_index.py",["--stage","embeddings","--execute"],"embeddings_official_v3.log")
    if not (index/"graph_manifest.json").exists():
        services=cfg.get('graph_ollama_urls',[cfg['ollama_url']])
        def shard(item):
            i,url=item
            run('build_official_index.py',['--stage','graph','--workers','4','--shard-count',str(len(services)),'--shard-index',str(i),'--ollama-url',url,'--execute'],f'graph_official_v3_shard_{i}.log')
        with ThreadPoolExecutor(max_workers=len(services)) as pool:
            for future in [pool.submit(shard,item) for item in enumerate(services)]:future.result()
        run('build_official_index.py',['--stage','finalize_graph','--execute'],'graph_official_v3_finalize.log')
    jobs=[]
    for method in ["closed_book","full_context","hybrid_rag","kg2rag"]:
        jobs.append((method,"original",200,"local","local",method+"_original_200"))
    jobs.append(("kg2rag","contextual",40,"local","local","kg2rag_contextual_40"))
    for variant in ["original","contextual"]:
        for name,planner,verifier in [("all_llama","local","local"),("qwen_llama_kimi","qwen","kimi"),("kimi_llama_astra","kimi","astra")]:
            for method in ["agent_no_rewrite","agent"]:
                jobs.append((method,variant,40,planner,verifier,method+"_"+name+"_"+variant))
    for method,variant,n,planner,verifier,name in jobs:
        summary=ROOT/"artifacts/runs_v3"/name/"summary.json"
        print(json.dumps({"running":name}),flush=True)
        run("evaluate_official.py",["--method",method,"--variant",variant,"--size",str(n),"--planner",planner,"--verifier",verifier,"--run-name",name,"--workers","4","--execute"],name+".log")
    sums=[json.loads((ROOT/"artifacts/runs_v3"/name/"summary.json").read_text()) for *_,name in jobs]
    if len(sums)!=17 or sum(s["n"] for s in sums)!=1320:raise RuntimeError("matrix_incomplete")
    (ROOT/"artifacts/official_matrix_complete_v3.json").write_text(json.dumps({"complete":True,"groups":17,"question_config_pairs":1320,"runs":[name for *_,name in jobs],"frozen_sha256":frozen["sha256"]},indent=2))
    print("OFFICIAL_V3_MATRIX_COMPLETE",flush=True)
if __name__=="__main__":main()
