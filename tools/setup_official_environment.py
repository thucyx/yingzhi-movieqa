"""Prepare isolated upstream dependencies, reusing the existing server PyTorch installation."""
import hashlib, json, os, subprocess, sys, urllib.request, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/data/chenyuxuan/hcai178/vllm125/venv19')
ENV=ROOT/'runtime/venv_official'
if not str(ROOT.resolve()).startswith('/data1/chenyuxuan/'):raise RuntimeError('server_data_disk_only')
def run(args,env=None):
    if (ROOT/'artifacts/state/STOP').exists():raise RuntimeError('stopped_by_user')
    subprocess.run(args,check=True,env=env)
if not (ENV/'bin/python').exists():
    run([str(BASE/'bin/python'),'-m','venv','--without-pip',str(ENV)])
sites=list((ENV/'lib').glob('python*/site-packages'))
assert len(sites)==1
oldsites=list((BASE/'lib').glob('python*/site-packages'))
assert len(oldsites)==1
(sites[0]/'server_torch.pth').write_text(str(oldsites[0])+'\n')
env=dict(os.environ,PIP_CACHE_DIR=str(ROOT/'runtime/pip-cache'),HF_HOME=str(ROOT/'runtime/hf-cache'),XDG_CACHE_HOME=str(ROOT/'runtime/cache'))
requirements=['numpy==1.26.4','networkx==3.4.2','FlagEmbedding==1.3.4',
              'llama-index-core==0.12.20','llama-index-llms-ollama==0.5.2',
              'llama-index-embeddings-ollama==0.5.0','ollama==0.4.7',
              'transformers==4.51.3','sentence-transformers==3.4.1','peft==0.14.0',
              'datasets==3.3.2','accelerate==1.4.0','pyarrow==19.0.1','pandas==2.2.3','scipy==1.15.2','scikit-learn==1.6.1','python-dateutil==2.9.0.post0','sentencepiece','ujson',
              'langgraph==1.0.4','nltk==3.9.1','fastapi','uvicorn','pillow']
run([str(ENV/'bin/python'),'-m','ensurepip','--upgrade'],env)
run([str(ENV/'bin/python'),'-m','pip','install','--index-url','https://pypi.tuna.tsinghua.edu.cn/simple','--disable-pip-version-check',*requirements],env)
cache=sites[0]/'llama_index/core/_static/nltk_cache'
manifest={}
for category,name in [('corpora','stopwords'),('tokenizers','punkt_tab')]:
    dest=cache/category;dest.mkdir(parents=True,exist_ok=True)
    archive=dest/(name+'.zip')
    if not archive.exists():
        url='https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/'+category+'/'+name+'.zip'
        run(['curl','-4','-fsSL','--connect-timeout','15','--max-time','90','--retry','2','--output',str(archive.with_suffix('.part')),url],env)
        archive.with_suffix('.part').replace(archive)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if not (dest/member).resolve().is_relative_to(dest.resolve()):raise ValueError('unsafe_nltk_archive')
        z.extractall(dest)
    manifest[name]=hashlib.sha256(archive.read_bytes()).hexdigest()
(ROOT/'runtime/nltk_sources.json').write_text(json.dumps(manifest,indent=2))
probe="import torch,networkx,numpy,FlagEmbedding; from llama_index.llms.ollama import Ollama; from llama_index.embeddings.ollama import OllamaEmbedding; print('OFFICIAL_IMPORTS_OK',torch.__version__,networkx.__version__,numpy.__version__); print(Ollama(model='llama3:8b').model_dump()); print(OllamaEmbedding(model_name='mxbai-embed-large').model_dump())"
run([str(ENV/'bin/python'),'-B','-c',probe],env)
print(json.dumps({'environment_ready':True,'python':str(ENV/'bin/python')}),flush=True)
