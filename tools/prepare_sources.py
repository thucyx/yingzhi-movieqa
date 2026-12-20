"""Acquire five independent source collections on the server data disk only."""
import base64,concurrent.futures,datetime,gzip,hashlib,json,subprocess,urllib.request,urllib.parse
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'data/sources'

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def api(url):
    req=urllib.request.Request(url,headers={'User-Agent':'MovieQA-coursework'})
    with urllib.request.urlopen(req,timeout=40) as r:return json.load(r)

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    manifest_path=DEST/'download_manifest.json'
    old=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'files':[]}
    previous={r['relative_path']:r for r in old['files']}
    specs=[]
    for source,name,url in [
        ('mpst','mpst.zip','https://www.kaggle.com/datasets/cryptexcode/mpst-movie-plot-synopses-with-tags'),
        ('wikipedia','wikipedia-movie-plots.zip','https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots')]:
        target=DEST/source/name;target.parent.mkdir(exist_ok=True)
        if not target.exists():
            existing=ROOT/'data'/name
            if not existing.is_file():raise FileNotFoundError(existing)
            existing.rename(target)
        specs.append({'source_id':source,'path':target,'url':url,'version':'existing_source_archive','existing':True})
    pins_path=DEST/'repository_pins.json'
    if pins_path.exists():pins=json.loads(pins_path.read_text())
    else:
        pins={name:api('https://api.github.com/repos/'+repo+'/commits/'+branch)['sha'] for name,repo,branch in [('fend16','papuarza/movie-json-data','master'),('imdb_movie_csv','EtherealShen/IMDB','main')]}
        pins_path.write_text(json.dumps(pins,indent=2))
    fend_files=['movies-coming-soon.json','movies-in-theaters.json','top-rated-indian-movies-01.json','top-rated-indian-movies-02.json','top-rated-movies-01.json','top-rated-movies-02.json']
    for name in fend_files:
        specs.append({'source_id':'fend16','path':DEST/'fend16'/name,'url':'https://raw.githubusercontent.com/papuarza/movie-json-data/'+pins['fend16']+'/json/'+name,'version':pins['fend16'],'requested_origin':'https://github.com/FEND16/movie-json-data','mirror':'https://github.com/papuarza/movie-json-data'})
    specs.append({'source_id':'imdb_movie_csv','path':DEST/'imdb_movie_csv/IMDB-Movie-Data.csv','url':'https://raw.githubusercontent.com/EtherealShen/IMDB/'+pins['imdb_movie_csv']+'/IMDB-Movie-Data.csv','version':pins['imdb_movie_csv']})
    for name in ['title.basics','title.akas','title.ratings','title.crew','title.principals','name.basics']:
        specs.append({'source_id':'imdb_noncommercial','path':DEST/'imdb_noncommercial'/(name+'.tsv.gz'),'url':'https://datasets.imdbws.com/'+name+'.tsv.gz','version':'snapshot_at_download'})
    def download(spec):
        p=spec['path'];p.parent.mkdir(parents=True,exist_ok=True)
        relative=p.relative_to(ROOT).as_posix()
        saved=previous.get(relative)
        if saved and p.exists() and saved['url']==spec['url'] and sha256(p)==saved['sha256']:return saved
        headers={}
        if not spec.get('existing') and spec['url'].startswith('https://raw.githubusercontent.com/'):
            owner,repo,commit,*parts=urllib.parse.urlparse(spec['url']).path.strip('/').split('/')
            transport='https://api.github.com/repos/'+owner+'/'+repo+'/contents/'+'/'.join(parts)+'?ref='+commit
            response=api(transport);data=base64.b64decode(response['content'])
            expected_blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if len(data)!=response['size'] or expected_blob!=response['sha']:raise ValueError('GitHub blob verification failed')
            temp=p.with_suffix(p.suffix+'.part');temp.write_bytes(data);temp.replace(p)
            headers={'Git-Blob-SHA':response['sha'],'transport_url':transport}
        elif not spec.get('existing'):
            with urllib.request.urlopen(urllib.request.Request(spec['url'],method='HEAD'),timeout=40) as response:
                headers={k:response.headers.get(k) for k in ['Content-Length','ETag','Last-Modified']}
            temp=p.with_suffix(p.suffix+'.part')
            print(json.dumps({'downloading':relative,'bytes':headers.get('Content-Length')}),flush=True)
            # Reuse a complete, CRC-verified gzip from the earlier transfer when
            # HEAD and GET returned different daily snapshots through caching.
            valid=False
            if temp.exists():
                try:
                    with gzip.open(temp,'rb') as f:
                        for block in iter(lambda:f.read(8*1024*1024),b''):pass
                    valid=True
                except (OSError,EOFError):pass
            if not valid:
                header_file=p.with_suffix(p.suffix+'.http-headers')
                subprocess.run(['curl','-4','--fail','--location','--silent','--show-error','--retry','2','--connect-timeout','25','--max-time','2400','--dump-header',str(header_file),'--output',str(temp),spec['url']],check=True)
                with gzip.open(temp,'rb') as f:
                    for block in iter(lambda:f.read(8*1024*1024),b''):pass
                headers={'GET_headers':header_file.read_text(errors='replace')}
                header_file.unlink()
            else:
                headers={'snapshot_note':'Existing complete HTTPS transfer verified by gzip CRC; HEAD response belongs to a different cached snapshot','verified_gzip_bytes':temp.stat().st_size}
            temp.replace(p)
        result={k:v for k,v in spec.items() if k not in {'path','existing'}}
        result.update(relative_path=relative,bytes=p.stat().st_size,sha256=sha256(p),retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),http_headers=headers)
        print(json.dumps({'ready':relative,'bytes':result['bytes'],'sha256':result['sha256']}),flush=True)
        return result
    records=[];errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for future in concurrent.futures.as_completed([pool.submit(download,s) for s in specs]):
            try:records.append(future.result())
            except Exception as exc:
                errors.append(str(exc));print(json.dumps({'download_error':str(exc)}),flush=True);continue
            combined={**previous,**{r['relative_path']:r for r in records}}
            manifest_path.write_text(json.dumps({'files':sorted(combined.values(),key=lambda x:x['relative_path'])},ensure_ascii=False,indent=2))
    if errors:raise RuntimeError('Source acquisition incomplete: '+'; '.join(errors))
    assert len(records)==15
    print(json.dumps({'source_downloads_complete':True,'files':len(records),'bytes':sum(r['bytes'] for r in records)}),flush=True)

if __name__=='__main__':main()
