"""Maintain an outbound tunnel and publish its current endpoint to GitHub Pages."""
import json,os,re,signal,subprocess,time,urllib.request
from pathlib import Path
STATE=Path(os.environ['YINGZHI_PUBLIC_STATE'])
REPO=STATE/'site-repo'
child=None
def git(*args):
    return subprocess.run(['git','-C',str(REPO),*args],check=True,capture_output=True,text=True,timeout=60)
def publish(url):
    for attempt in range(6):
        try:
            git('pull','--ff-only','origin','main')
            p=REPO/'site/endpoint.json'
            previous=json.loads(p.read_text()) if p.exists() else {}
            if previous.get('api_base')==url:return
            p.write_text(json.dumps({'api_base':url,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})+'\n')
            git('add','site/endpoint.json');git('commit','-m','Update live service endpoint');git('push','origin','main')
            print('Published current endpoint',flush=True);return
        except Exception as e:
            print('Endpoint publication retry',attempt+1,type(e).__name__,flush=True);time.sleep(10)
    raise RuntimeError('endpoint_publication_failed')
def stop(*_):
    if child:child.terminate()
    raise SystemExit()
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
while True:
    child=subprocess.Popen([str(STATE/'cloudflared'),'tunnel','--url','http://127.0.0.1:18091','--protocol','http2','--no-autoupdate'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    published=False
    try:
        for line in child.stdout:
            match=re.search(r'https://[a-z0-9-]+\.trycloudflare\.com',line)
            if match and not published:
                url=match[0]
                (STATE/'endpoint.json').write_text(json.dumps({'api_base':url}))
                publish(url);published=True
            if 'Registered tunnel connection' in line:print('Tunnel connected',flush=True)
        child.wait()
    finally:
        if child.poll() is None:child.terminate();child.wait(timeout=15)
    time.sleep(10)
