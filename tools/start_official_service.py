"""Start an isolated CUDA Ollama instance without downloading or generating."""
import argparse,json,os,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',default='0');p.add_argument('--port',type=int,default=19894);args=p.parse_args()
    cfg=json.loads((ROOT/'config_official.json').read_text())
    if Path(cfg['stop_file']).exists() or (Path(cfg['state_dir'])/'STOP').exists():raise RuntimeError('stopped_by_user')
    url=f'http://127.0.0.1:{args.port}'
    try:
        with urllib.request.urlopen(url+'/api/version',timeout=2) as response:
            print(json.dumps({'already_running':True,'port':args.port,'version':json.load(response)}));return
    except OSError:pass
    used=int(subprocess.check_output(['nvidia-smi','--id='+args.gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
    if used>256:raise RuntimeError('selected_gpu_is_occupied')
    env=dict(os.environ,OLLAMA_HOST=f'127.0.0.1:{args.port}',OLLAMA_MODELS=str(ROOT/'models/ollama'),
             CUDA_VISIBLE_DEVICES=args.gpu,OLLAMA_CONTEXT_LENGTH='8192',OLLAMA_NUM_PARALLEL='4',
             OLLAMA_MAX_LOADED_MODELS='2',OLLAMA_KEEP_ALIVE='30m',OLLAMA_LOAD_TIMEOUT='600',
             OLLAMA_FLASH_ATTENTION='1',OLLAMA_VULKAN='false',OLLAMA_LLM_LIBRARY='cuda_v12',
             OLLAMA_NO_CLOUD='true',TMPDIR=str(ROOT/'runtime/tmp'))
    binary=ROOT/'runtime/ollama/bin/ollama';service_home=ROOT/'runtime/ollama_home'
    with (ROOT/f'logs/ollama_cuda_{args.port}.log').open('ab') as log:
        child=subprocess.Popen(['bwrap','--bind','/','/','--bind',str(service_home),'/home/chenyuxuan','--proc','/proc','--dev-bind','/dev','/dev',str(binary),'serve'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record={'pid':child.pid,'executable':str(binary),'gpu':args.gpu,'port':args.port,'backend':'CUDA'}
    (ROOT/f'runtime/ollama_{args.port}_process.json').write_text(json.dumps(record))
    if args.port==19894:(ROOT/'runtime/ollama_process.json').write_text(json.dumps(record))
    for _ in range(30):
        if child.poll() is not None:raise RuntimeError('service_exited')
        try:
            with urllib.request.urlopen(url+'/api/version',timeout=2) as response:
                print(json.dumps(dict(record,version=json.load(response))),flush=True);return
        except OSError:time.sleep(.5)
    raise RuntimeError('startup_timeout')

if __name__=='__main__':main()
