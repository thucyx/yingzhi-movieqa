"""Start or restart the task-local web process without touching other services."""
import argparse,json,os,signal,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--restart',action='store_true');parser.add_argument('--config',default='config_official.json');args=parser.parse_args()
    saved=ROOT/'artifacts/state/web_process.json'
    if saved.exists():
        d=json.loads(saved.read_text());p=Path('/proc')/str(d['pid'])
        if p.exists():
            stat=(p/'stat').read_text().split(') ',1)[1].split()
            cmd=(p/'cmdline').read_bytes().split(b'\0')
            if stat[19]==d['start'] and (p/'cwd').resolve()==ROOT and b'18090' in cmd:
                if not args.restart:print('Web service is already running');return
                os.kill(d['pid'],signal.SIGTERM)
                for _ in range(30):
                    if not p.exists():break
                    time.sleep(.2)
    env=dict(os.environ,MOVIEQA_CONFIG=args.config,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    log=(ROOT/'logs/web_official_v3.log').open('ab')
    proc=subprocess.Popen(['bash','tools/run_official_with_keys.sh','-m','uvicorn','movieqa.web:create_app','--factory','--host','127.0.0.1','--port','18090'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    stat=(Path('/proc')/str(proc.pid)/'stat').read_text().split(') ',1)[1].split()
    saved.write_text(json.dumps({'pid':proc.pid,'start':stat[19]}))
    for _ in range(90):
        if proc.poll() is not None:raise RuntimeError('Web startup failed')
        try:
            with urllib.request.urlopen('http://127.0.0.1:18090/api/status',timeout=2) as response:d=json.load(response)
            print(json.dumps({'ready':d['ready'],'chunks':d['chunks'],'graph_edges':d['graph_edges'],'pid':proc.pid}));return
        except OSError:time.sleep(.5)
    raise RuntimeError('Web startup deadline')

if __name__=='__main__':main()
