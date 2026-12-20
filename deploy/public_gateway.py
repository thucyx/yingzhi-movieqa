"""Small authenticated HTTPS-tunnel gateway; never expose the private API directly."""
import hashlib,hmac,json,os,re,secrets,sqlite3,threading,time,urllib.request,urllib.error
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

STATE=Path(os.environ['YINGZHI_PUBLIC_STATE']);STATE.mkdir(parents=True,exist_ok=True)
CODE=(STATE/'access_code').read_text().strip()
ORIGIN=os.environ.get('YINGZHI_ORIGIN','https://thucyx.github.io')
UPSTREAM=os.environ.get('YINGZHI_UPSTREAM','http://127.0.0.1:18090')
JOBS={};LOCK=threading.Lock();SLOTS=threading.BoundedSemaphore(2)
def db():return sqlite3.connect(STATE/'ownership.sqlite3',timeout=30)
with db() as c:c.execute('CREATE TABLE IF NOT EXISTS owners(chat TEXT PRIMARY KEY,owner TEXT NOT NULL)')
def upstream(path,method='GET',payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    request=urllib.request.Request(UPSTREAM+path,data=data,method=method,headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=900) as r:return r.status,json.load(r)
    except urllib.error.HTTPError as e:
        try:return e.code,json.load(e)
        except ValueError:return e.code,{'detail':'upstream_request_failed'}
    except Exception:return 503,{'detail':'问答服务暂时不可用，请稍后重试。'}
def work(job,path,payload):
    try:
        status,result=upstream(path,'POST',payload)
        with LOCK:JOBS[job].update(status='done',http_status=status,result=result)
    finally:SLOTS.release()

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,status,data):
        body=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        if self.headers.get('Origin')==ORIGIN:
            self.send_header('Access-Control-Allow-Origin',ORIGIN)
            self.send_header('Vary','Origin')
        self.end_headers();self.wfile.write(body)
    def do_OPTIONS(self):
        if self.headers.get('Origin')!=ORIGIN:return self.reply(403,{'detail':'origin_not_allowed'})
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin',ORIGIN)
        self.send_header('Access-Control-Allow-Methods','GET,POST,PATCH,DELETE,OPTIONS')
        self.send_header('Access-Control-Allow-Headers','Authorization,Content-Type,X-Yingzhi-Client')
        self.send_header('Access-Control-Max-Age','600');self.end_headers()
    def route(self):
        if self.path=='/healthz' and self.command=='GET':return self.reply(200,{'service':'yingzhi','ready':True})
        if self.headers.get('Origin') not in (None,ORIGIN):return self.reply(403,{'detail':'origin_not_allowed'})
        supplied=self.headers.get('Authorization','').removeprefix('Bearer ')
        if not hmac.compare_digest(supplied.encode(),CODE.encode()):return self.reply(401,{'detail':'访问码不正确，请重新输入。'})
        client=self.headers.get('X-Yingzhi-Client','')
        if not re.fullmatch('[a-zA-Z0-9-]{24,80}',client):return self.reply(400,{'detail':'invalid_client'})
        owner=hashlib.sha256(client.encode()).hexdigest()
        try:length=int(self.headers.get('Content-Length','0'))
        except ValueError:return self.reply(400,{'detail':'invalid_length'})
        if not 0<=length<=32768:return self.reply(413,{'detail':'request_too_large'})
        try:payload=json.loads(self.rfile.read(length)) if length else None
        except (ValueError,UnicodeError):return self.reply(400,{'detail':'invalid_json'})
        path=self.path
        if path in ('/api/status','/api/movies') and self.command=='GET':return self.reply(*upstream(path))
        if path=='/api/chats':
            if self.command=='GET':
                status,chats=upstream(path)
                if status!=200:return self.reply(status,chats)
                with db() as c:owned={r[0] for r in c.execute('SELECT chat FROM owners WHERE owner=?',(owner,))}
                return self.reply(200,[chat for chat in chats if chat['id'] in owned])
            if self.command=='POST':
                status,result=upstream(path,'POST',payload)
                if status==200:
                    with db() as c:c.execute('INSERT INTO owners VALUES(?,?)',(result['id'],owner))
                return self.reply(status,result)
        match=re.fullmatch(r'/api/jobs/([a-f0-9]{32})',path)
        if match and self.command=='GET':
            with LOCK:job=JOBS.get(match[1],{}).copy()
            if job.get('owner')!=owner:return self.reply(404,{'detail':'job_not_found'})
            job.pop('owner',None);return self.reply(200,job)
        match=re.fullmatch(r'/api/chats/([a-f0-9]{32})(/ask)?',path)
        if not match:return self.reply(404,{'detail':'not_found'})
        with db() as c:allowed=c.execute('SELECT 1 FROM owners WHERE chat=? AND owner=?',(match[1],owner)).fetchone()
        if not allowed:return self.reply(404,{'detail':'chat_not_found'})
        if match[2]:
            if self.command!='POST':return self.reply(405,{'detail':'method_not_allowed'})
            if not isinstance(payload,dict):return self.reply(400,{'detail':'invalid_question'})
            if not SLOTS.acquire(blocking=False):return self.reply(429,{'detail':'正在处理其他问题，请稍后再试。'})
            with LOCK:
                if any(j['owner']==owner and j['status']=='pending' for j in JOBS.values()):
                    SLOTS.release();return self.reply(409,{'detail':'请等待当前回答完成。'})
                for key in [k for k,v in JOBS.items() if v['status']=='done' and time.time()-v['created']>3600]:del JOBS[key]
                job=secrets.token_hex(16);JOBS[job]={'owner':owner,'status':'pending','created':time.time()}
            threading.Thread(target=work,args=(job,path,payload),daemon=True).start()
            return self.reply(202,{'job_id':job})
        if self.command not in ('GET','PATCH','DELETE'):return self.reply(405,{'detail':'method_not_allowed'})
        return self.reply(*upstream(path,self.command,payload))
    do_GET=do_POST=do_PATCH=do_DELETE=route

if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',int(os.environ.get('YINGZHI_GATEWAY_PORT','18091'))),Handler).serve_forever()
