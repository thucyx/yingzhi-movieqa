"""Source-preserving document collection. No QA fields are consumed here."""
from collections import defaultdict
import hashlib,re,unicodedata
from .retrieval import split_chunks

SOURCE_CODES={'mpst':'mpst','wikipedia':'wiki','fend16':'fend','imdb_movie_csv':'csv','imdb_noncommercial':'imdb'}

def normalize_title(value):
    return ''.join(c for c in unicodedata.normalize('NFKC',str(value)).casefold() if c.isalnum())

def normalized_text(value):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',value)).strip()

class MovieMatcher:
    def __init__(self,movies,aliases=None):
        self.direct=defaultdict(set);self.aliases=defaultdict(set)
        self.movies={m['imdb_key']:m for m in movies}
        for mid,m in self.movies.items():
            self.direct[(normalize_title(m['name']),str(m['year']))].add(mid)
            for title in (aliases or {}).get(mid,[]):
                self.aliases[(normalize_title(title),str(m['year']))].add(mid)

    def match(self,title,year):
        key=(normalize_title(title),str(year))
        ids=self.direct.get(key) or self.aliases.get(key,set())
        return next(iter(ids)) if len(ids)==1 else None

def document(movie,source_id,record_id,kind,text,provenance):
    text=str(text).strip()
    if not text:return None
    text_hash=hashlib.sha256(text.encode()).hexdigest()
    key='\0'.join([source_id,str(record_id),kind,text_hash])
    docid=movie['imdb_key']+':'+SOURCE_CODES[source_id]+':'+hashlib.sha256(key.encode()).hexdigest()[:12]
    return {'doc_id':docid,'movie_id':movie['imdb_key'],'title':movie['name'],'source_id':source_id,'source_record_id':str(record_id),'kind':kind,'text':text,'text_sha256':text_hash,'source':dict(provenance,collection=source_id,record_id=str(record_id),text_sha256=text_hash)}

def assemble(documents):
    """Keep every distinct source record; deduplicate only searchable text chunks."""
    by_id={}
    for d in documents:
        if d is None:continue
        if d['doc_id'] in by_id and d!=by_id[d['doc_id']]:raise ValueError('document_id_collision')
        by_id[d['doc_id']]=d
    docs=sorted(by_id.values(),key=lambda d:(d['movie_id'],d['source_id'],d['doc_id']))
    chunks=[];seen={};movie_docs=defaultdict(list)
    for d in docs:
        movie_docs[d['movie_id']].append(d['doc_id'])
        for i,c in enumerate(split_chunks(d['text'],d['movie_id'],d['title'],d['source'],160)):
            ref={'doc_id':d['doc_id'],'source_id':d['source_id'],'source_record_id':d['source_record_id'],'source':d['source']}
            identity=(d['movie_id'],normalized_text(c['text']))
            if identity in seen:
                seen[identity]['sources'].append(ref)
                continue
            c.update(id=d['doc_id']+':'+str(i).zfill(3),doc_id=d['doc_id'],kind=d['kind'],sources=[ref])
            chunks.append(c);seen[identity]=c
    assert len({c['id'] for c in chunks})==len(chunks)
    return {'schema':'movieqa.multisource.v2','movies':[{'movie_id':mid,'document_ids':ids} for mid,ids in sorted(movie_docs.items())],'documents':docs},chunks
