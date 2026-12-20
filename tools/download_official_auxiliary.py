"""Download pinned reranker weights and tokenizers to this project's server data disk."""
import concurrent.futures,json,os,subprocess,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MODELS=[
 ("BAAI/bge-reranker-large","55611d7bca2a7133960a6d3b71e083071bbfc312","bge-reranker-large",False),
 ("NousResearch/Meta-Llama-3-8B-Instruct",None,"llama3-tokenizer",True),
 ("mixedbread-ai/mxbai-embed-large-v1",None,"mxbai-tokenizer",True)]
def fetch(repo,revision,folder,tokenizer_only):
 dest=ROOT/'models'/folder;dest.mkdir(parents=True,exist_ok=True)
 with urllib.request.urlopen('https://hf-mirror.com/api/models/'+repo,timeout=30) as response:meta=json.load(response)
 revision=revision or meta['sha']
 names={x['rfilename'] for x in meta['siblings']}
 wanted={'config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model','vocab.txt','vocab.json','merges.txt'}
 if not tokenizer_only:wanted.add('model.safetensors' if 'model.safetensors' in names else 'pytorch_model.bin')
 for name in sorted(wanted & names):
  if (ROOT/'artifacts/state/STOP').exists():raise RuntimeError('stopped_by_user')
  p=dest/name
  if p.exists() and p.stat().st_size:continue
  part=p.with_name(p.name+'.part')
  url='https://hf-mirror.com/'+repo+'/resolve/'+revision+'/'+name
  subprocess.run(['curl','-4','--http1.1','-fL','--retry','8','--retry-all-errors','--retry-delay','3','--connect-timeout','20','--max-time','3600','--continue-at','-','--output',str(part),url],check=True)
  part.replace(p)
 (dest/'SOURCE.json').write_text(json.dumps({'repo':repo,'revision':revision,'tokenizer_only':tokenizer_only,'files':sorted(wanted & names)},indent=2))
 print(json.dumps({'downloaded':folder,'revision':revision}),flush=True)
if __name__=='__main__':
 if not str(ROOT.resolve()).startswith('/data1/chenyuxuan/'):raise RuntimeError('server_only')
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for f in [pool.submit(fetch,*m) for m in MODELS]:f.result()
