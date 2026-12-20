"""Build a five-source corpus in a fresh staging index; never overwrite another source."""
import argparse,csv,gzip,hashlib,io,json,sys,zipfile
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from movieqa.data import load_dataset,read_json,write_json
from movieqa.multisource import MovieMatcher,assemble,document,normalize_title,normalized_text

def csv_zip(path):
    with zipfile.ZipFile(path) as z:
        files=[n for n in z.namelist() if n.endswith('.csv')]
        if len(files)!=1:raise ValueError('Expected exactly one CSV: '+str(path))
        with z.open(files[0]) as raw:
            yield from csv.DictReader(io.TextIOWrapper(raw,encoding='utf-8-sig'))

def selected_tsv(path,wanted,key):
    with gzip.open(path,'rt',encoding='utf8',newline='') as f:
        header=f.readline().rstrip('\r\n').split('\t');pos=header.index(key)
        for line in f:
            if pos==0 and line.partition('\t')[0] not in wanted:continue
            values=line.rstrip('\r\n').split('\t')
            if len(values)!=len(header):raise ValueError('Invalid TSV row in '+str(path))
            if values[pos] in wanted:
                yield {k:None if v=='\\N' else v for k,v in zip(header,values)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--source-dir',default='data/sources');p.add_argument('--data-dir',default='data');p.add_argument('--index-dir',default='artifacts/index_v2_staging');args=p.parse_args()
    sources=Path(args.source_dir);dest=Path(args.index_dir)
    movies,qa,splits=load_dataset(args.data_dir);lookup={m['imdb_key']:m for m in movies};ids=set(lookup)
    downloads=read_json(sources/'download_manifest.json')['files']
    assert len(downloads)==15
    entries={Path(r['relative_path']).name:r for r in downloads}
    def provenance(name,**extra):
        r=entries[name]
        return {'url':r['url'],'snapshot':r['version'],'archive_sha256':r['sha256'],'retrieved_utc':r['retrieved_utc'],**{k:r[k] for k in ['requested_origin','mirror'] if k in r},**extra}
    imdb=sources/'imdb_noncommercial'
    basics={r['tconst']:r for r in selected_tsv(imdb/'title.basics.tsv.gz',ids,'tconst')}
    print(json.dumps({'imdb_basics':len(basics)}),flush=True)
    aliases=defaultdict(set)
    for mid,r in basics.items():aliases[mid].update(v for v in [r['primaryTitle'],r['originalTitle']] if v)
    for r in selected_tsv(imdb/'title.akas.tsv.gz',ids,'titleId'):
        if r['title']:aliases[r['titleId']].add(r['title'])
    ratings={r['tconst']:r for r in selected_tsv(imdb/'title.ratings.tsv.gz',ids,'tconst')}
    crew={r['tconst']:r for r in selected_tsv(imdb/'title.crew.tsv.gz',ids,'tconst')}
    principals=defaultdict(list)
    for r in selected_tsv(imdb/'title.principals.tsv.gz',ids,'tconst'):principals[r['tconst']].append(r)
    needed=set(r['nconst'] for rows in principals.values() for r in rows)
    for r in crew.values():
        for key in ['directors','writers']:needed.update((r[key] or '').split(','))
    needed.discard('')
    names={r['nconst']:r for r in selected_tsv(imdb/'name.basics.tsv.gz',needed,'nconst')}
    print(json.dumps({'imdb_people':len(names),'alias_titles':sum(map(len,aliases.values()))}),flush=True)
    matcher=MovieMatcher(movies,aliases);direct_matcher=MovieMatcher(movies)
    documents=[];unmatched=[];raw_counts=Counter();expected_pairs=set();plot_texts=defaultdict(dict)
    def add(mid,source,key,kind,text,origin):
        d=document(lookup[mid],source,key,kind,text,origin)
        if d:documents.append(d)
    def reject(source,key,title,year,reason):unmatched.append({'source_id':source,'record_id':str(key),'title':title,'year':year,'reason':reason})
    for i,r in enumerate(csv_zip(sources/'mpst/mpst.zip')):
        raw_counts['mpst']+=1;mid=r['imdb_id'].strip()
        if mid not in ids:continue
        text=r['plot_synopsis'].strip()
        add(mid,'mpst',mid,'plot',text,provenance('mpst.zip',record_imdb_id=mid,source_title=r['title'],original_source=r.get('synopsis_source'),alignment='exact_imdb_id'))
        if text:expected_pairs.add((mid,'mpst'));plot_texts[mid]['mpst']=text
    wiki_rows=list(csv_zip(sources/'wikipedia/wikipedia-movie-plots.zip'))
    wiki_keys=Counter((normalize_title(r['Title']),str(r['Release Year'])) for r in wiki_rows)
    for i,r in enumerate(wiki_rows):
        raw_counts['wikipedia']+=1;key=(normalize_title(r['Title']),str(r['Release Year']))
        mid=matcher.match(r['Title'],r['Release Year'])
        if not mid:continue
        if wiki_keys[key]!=1:
            reject('wikipedia',i,r['Title'],r['Release Year'],'ambiguous_source_title_year');continue
        text=r['Plot'].strip()
        add(mid,'wikipedia',str(i),'plot',text,provenance('wikipedia-movie-plots.zip',original_source='wikipedia',article_url=r['Wiki Page'],source_title=r['Title'],source_year=r['Release Year'],alignment='unique_title_or_alias_and_year'))
        if text and direct_matcher.match(r['Title'],r['Release Year']):expected_pairs.add((mid,'wikipedia'));plot_texts[mid]['wikipedia']=text
    def title_movie(source,key,title,year):
        mid=matcher.match(title,year)
        if mid is None:reject(source,key,title,year,'no_unique_movieqa_title_year_match')
        return mid
    def metadata_text(title,pairs):
        return '\n'.join(title+': '+label+' = '+str(value)+'.' for label,value in pairs if value not in [None,'',[],{}])
    for path in sorted((sources/'fend16').glob('*.json')):
        for i,r in enumerate(read_json(path)):
            raw_counts['fend16']+=1;key=path.name+':'+str(i)
            mid=title_movie('fend16',key,r.get('title',''),r.get('year',''))
            if not mid:continue
            origin=provenance(path.name,source_title=r.get('title'),source_year=r.get('year'),alignment='unique_title_or_alias_and_year',historical_snapshot=True)
            add(mid,'fend16',key,'synopsis',r.get('storyline',''),origin)
            facts=[('release year',r.get('year')),('genres',', '.join(r.get('genres') or [])),('actors',', '.join(r.get('actors') or [])),('running time (ISO 8601)',r.get('duration')),('historical IMDb rating',r.get('imdbRating')),('content rating',r.get('contentRating'))]
            add(mid,'fend16',key,'metadata',metadata_text(lookup[mid]['name'],facts),origin)
    with (sources/'imdb_movie_csv/IMDB-Movie-Data.csv').open(encoding='utf-8-sig',newline='') as f:
        for i,r in enumerate(csv.DictReader(f)):
            raw_counts['imdb_movie_csv']+=1;mid=title_movie('imdb_movie_csv',i,r['Title'],r['Year'])
            if not mid:continue
            origin=provenance('IMDB-Movie-Data.csv',source_title=r['Title'],source_year=r['Year'],alignment='unique_title_or_alias_and_year',historical_snapshot=True)
            add(mid,'imdb_movie_csv',str(i),'synopsis',r['Description'],origin)
            keys={'Year':'release year','Genre':'genres','Director':'director','Actors':'actors','Runtime (Minutes)':'runtime minutes','Rating':'historical rating','Votes':'historical vote count','Revenue (Millions)':'historical revenue in millions','Metascore':'historical Metascore'}
            add(mid,'imdb_movie_csv',str(i),'metadata',metadata_text(lookup[mid]['name'],[(label,r.get(k)) for k,label in keys.items()]),origin)
    for mid,r in sorted(basics.items()):
        raw_counts['imdb_noncommercial']+=1;title=lookup[mid]['name'];people=lambda key:', '.join(names.get(n,{}).get('primaryName',n) for n in (crew.get(mid,{}).get(key) or '').split(',') if n)
        facts=[('IMDb ID',mid),('primary title',r['primaryTitle']),('original title',r['originalTitle']),('release year',r['startYear']),('title type',r['titleType']),('runtime minutes',r['runtimeMinutes']),('genres',r['genres']),('directors',people('directors')),('writers',people('writers'))]
        if mid in ratings:facts += [('IMDb average rating at snapshot',ratings[mid]['averageRating']),('IMDb votes at snapshot',ratings[mid]['numVotes'])]
        for person in sorted(principals[mid],key=lambda x:int(x['ordering'])):
            name=names.get(person['nconst'],{}).get('primaryName',person['nconst'])
            value=name+' ('+person['nconst']+')'
            if person['characters']:value+='; credited character(s) '+person['characters']
            facts.append(('credited '+person['category'],value))
        origin=provenance('title.basics.tsv.gz',record_imdb_id=mid,alignment='exact_imdb_id',collection_files=[{k:e[k] for k in ['relative_path','sha256','retrieved_utc']} for e in downloads if e['source_id']=='imdb_noncommercial'])
        add(mid,'imdb_noncommercial',mid,'metadata',metadata_text(title,facts),origin)
    corpus,chunks=assemble(documents);documents=corpus['documents']
    actual_pairs={(d['movie_id'],d['source_id']) for d in documents}
    missing=expected_pairs-actual_pairs
    if missing:raise AssertionError('Lost a source document: '+str(sorted(missing)))
    differences=[mid for mid,v in plot_texts.items() if len(v)==2 and normalized_text(v['mpst'])!=normalized_text(v['wikipedia'])]
    for mid in differences:assert (mid,'mpst') in actual_pairs and (mid,'wikipedia') in actual_pairs
    counts={source:{'raw_records_considered':raw_counts[source],'documents':sum(d['source_id']==source for d in documents),'matched_movies':len({d['movie_id'] for d in documents if d['source_id']==source}),'indexed_chunks_with_source':sum(any(s['source_id']==source for s in c['sources']) for c in chunks)} for source in ['mpst','wikipedia','fend16','imdb_movie_csv','imdb_noncommercial']}
    covered={d['movie_id'] for d in documents};plots={d['movie_id'] for d in documents if d['kind']=='plot'}
    manifest={'schema':'movieqa.multisource.v2','corpus_variant':'MovieQA questions + five-source fused corpus','official_movieqa_stories':False,'sources':counts,'source_files':downloads,'matched_movies':len(covered),'long_plot_movies':len(plots),'total_movies':len(movies),'documents':len(documents),'chunks':len(chunks),'document_kinds':dict(Counter(d['kind'] for d in documents)),'coverage_by_split':{s:{'covered_movies':len(set(mids)&covered),'long_plot_movies':len(set(mids)&plots),'total_movies':len(mids),'covered_questions':sum(q['qid'].startswith(s+':') and q['imdb_key'] in covered for q in qa)} for s,mids in splits.items()},'source_preservation_audit':{'expected_source_movie_pairs':len(expected_pairs),'missing_pairs':len(missing),'different_long_plot_pairs_preserved':len(differences),'raw_sources_never_overwrite_each_other':True},'unmatched_records':len(unmatched),'retrieval_deduplication':'identical normalized chunk text within the same movie, preserving all source references'}
    write_json(dest/'corpus.json',corpus);write_json(dest/'chunks.json',chunks);write_json(dest/'unmatched_records.json',unmatched);write_json(dest/'corpus_manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k!='source_files'},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
