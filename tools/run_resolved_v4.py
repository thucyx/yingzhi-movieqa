"""Six full-Agent groups only. Requires a separately approved, capped v4 config."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='config_resolved_v4.json')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    root=Path.cwd();source=Path(__file__).resolve().parents[1]
    jobs=[(variant,name,planner,verifier) for variant in ['original','contextual']
          for name,planner,verifier in [('all_llama','local','local'),('qwen_llama_kimi','qwen','kimi'),('kimi_llama_astra','kimi','astra')]]
    print(json.dumps({'protocol':'movieqa-official-resolved-v4','groups':6,'question_configuration_pairs':240,
        'additional_generation_caps':{'local':1360,'qwen':80,'kimi':400,'astra':320},
        'primary_efficiency':'answerer_initial','reuse':'v3 baselines and no-rewrite groups; recompute initial-answer metrics',
        'execute':args.execute}),flush=True)
    if not args.execute:return
    cfg=json.loads(Path(args.config).read_text())
    if cfg.get('protocol')!='movieqa-official-resolved-v4' or not cfg.get('authorization',{}).get('enabled'):
        raise RuntimeError('resolved_v4_batch_not_authorized')
    if not cfg.get('authorization',{}).get('resolved_v4_explicit_approval'):
        raise RuntimeError('resolved_v4_explicit_approval_required')
    frozen=json.loads((root/'reproduce/FROZEN_RESOLVED_V4_SOURCE.json').read_text())
    for name,digest in frozen['files'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('frozen_v4_source_changed:'+name)
    env=dict(os.environ,PYTHONHASHSEED='0',CUDA_VISIBLE_DEVICES='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for variant,name,planner,verifier in jobs:
        if Path(cfg['stop_file']).exists() or (Path(cfg['state_dir'])/'STOP').exists():
            raise RuntimeError('stopped_by_user')
        run_name='agent_'+name+'_'+variant
        log=root/'logs'/('resolved_v4_'+run_name+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('ab') as output:
            bootstrap="from transformers import AutoTokenizer; import runpy,sys; target=sys.argv.pop(1); runpy.run_path(target,run_name='__main__')"
            subprocess.run([sys.executable,'-u','-c',bootstrap,str(source/'tools/evaluate_official.py'),
                '--config',str(Path(args.config).resolve()),'--method','agent','--variant',variant,'--size','40',
                '--planner',planner,'--verifier',verifier,'--run-name',run_name,'--runs-dir','artifacts/runs_v4',
                '--workers','4','--execute'],cwd=root,env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
    summaries=[json.loads((root/'artifacts/runs_v4'/('agent_'+name+'_'+variant)/'summary.json').read_text()) for variant,name,_,_ in jobs]
    assert len(summaries)==6 and sum(s['n'] for s in summaries)==240
    (root/'artifacts/resolved_v4_complete.json').write_text(json.dumps({'complete':True,'groups':6,'pairs':240,'runs':[s['run_name'] for s in summaries]}))
    print('RESOLVED_V4_COMPLETE',flush=True)

if __name__=='__main__':main()
