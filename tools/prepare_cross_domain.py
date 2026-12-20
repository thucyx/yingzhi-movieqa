"""Download only on the server data disk, freeze samples and prepare KG2RAG chunks."""
import argparse
import hashlib
import json
import os
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from movieqa.cross_domain import (PROTOCOL, SEED, select_coqa, select_pubmedqa, validate_samples,
                                  validate_cross_domain_paths, validate_raw_sources)
from movieqa.data import read_json, write_json, digest

SOURCES = {
    "coqa-dev-v1.0.json": ["https://downloads.cs.stanford.edu/nlp/data/coqa/coqa-dev-v1.0.json",
                           "https://nlp.stanford.edu/data/coqa/coqa-dev-v1.0.json"],
    "coqa-evaluate-v1.0.py": ["https://downloads.cs.stanford.edu/nlp/data/coqa/evaluate-v1.0.py",
                             "https://nlp.stanford.edu/data/coqa/evaluate-v1.0.py",
                             "https://raw.githubusercontent.com/stanfordnlp/coqa-baselines/master/scripts/evaluate-v1.0.py"],
    "ori_pqal.json": ["https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"],
    "test_ground_truth.json": ["https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/test_ground_truth.json"],
}


def download_sources(raw):
    if os.name == "nt" or not any(parent.name.startswith("data") for parent in raw.resolve().parents):
        raise RuntimeError("downloads_require_server_data_disk")
    raw.mkdir(parents=True, exist_ok=True)
    fetched = {}
    for filename, urls in SOURCES.items():
        path = raw / filename
        if path.exists():
            fetched[filename] = {"status": "existing", "url": urls[0]}
            continue
        errors = []
        for url in urls:
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "MovieQA-Agent research evaluation"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    body = response.read(20 * 1024 * 1024 + 1)
                if len(body) > 20 * 1024 * 1024:
                    raise ValueError("unexpected_source_size")
                if filename.endswith(".json"):
                    json.loads(body)
                else:
                    compile(body, str(path), "exec")
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_bytes(body)
                tmp.replace(path)
                fetched[filename] = {"status": "downloaded", "url": url}
                break
            except Exception as exc:
                errors.append(type(exc).__name__)
        else:
            raise RuntimeError("source_unavailable:" + filename + ":" + ",".join(errors))
    return fetched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_cross_domain.json")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    data, index = validate_cross_domain_paths(config)
    raw = data / "raw"
    if args.download:
        download_sources(raw)
    for name in SOURCES:
        if not (raw / name).is_file():
            raise FileNotFoundError("missing_server_source:" + str(raw / name))
    coqa = read_json(raw / "coqa-dev-v1.0.json")
    pubmed = read_json(raw / "ori_pqal.json")
    labels = read_json(raw / "test_ground_truth.json")
    if len(labels) != 500 or Counter(labels.values()) != {"yes": 276, "no": 169, "maybe": 55}:
        raise ValueError("unexpected_official_pubmed_test_split")
    a, ag, ad, ae = select_coqa(coqa)
    b, bg, bd, be = select_pubmedqa(pubmed, labels)
    samples, gold, docs = a + b, dict(ag, **bg), ad + bd
    validate_samples(samples, gold, docs)
    from movieqa.official import load_tokenizer, UPSTREAM_COMMIT
    from tools.prepare_official import segments
    tokenizer = load_tokenizer(config["embed_tokenizer_dir"])
    chunks = []
    for doc in docs:
        label = doc["title"].replace("##", " ")
        for number, text in enumerate(segments(doc["text"], label + ": ", tokenizer, limit=500)):
            chunks.append({"id": label + "##" + str(number), "doc_id": doc["doc_id"],
                           "movie_id": doc["movie_id"], "scope_id": doc["scope_id"],
                           "title": doc["title"], "kind": doc["kind"], "text": text,
                           "source": doc["source"], "sources": [dict(doc["source"], source_id=doc["source_id"])],
                           "official_document": label, "official_sequence": number,
                           "official_text": label + ": " + text + "\n"})
    if len(chunks) > 400:
        raise RuntimeError("approved_graph_call_cap_exceeded")
    corpus = {"protocol": PROTOCOL, "documents": docs}
    source_hashes = {n: hashlib.sha256((raw / n).read_bytes()).hexdigest() for n in SOURCES}
    manifest = {
        "protocol": PROTOCOL, "seed": SEED, "upstream_commit": UPSTREAM_COMMIT,
        "sample_size": len(samples), "dataset_counts": dict(Counter(s["dataset"] for s in samples)),
        "coqa_source_counts": dict(Counter(s["source"] for s in a)),
        "coqa_eligible_dialogues": ae, "pubmed_test_class_counts": be,
        "pubmed_selected_class_counts": dict(Counter(g["label"] for g in bg.values())),
        "selection": {"coqa_turns": [2, 3, 4], "coqa_one_turn_per_dialogue": True,
                      "coqa_all_references_answerable": True, "coqa_history": "all preceding primary QA turns",
                      "pubmed_split": "official 500-item test subset", "retrieval_scope": "provided document"},
        "qids": [s["qid"] for s in samples], "public_sha256": digest(samples),
        "gold_sha256": digest(gold), "corpus_sha256": digest(corpus), "chunks_sha256": digest(chunks),
        "source_sha256": source_hashes, "source_urls": SOURCES,
        "documents": len(docs), "chunks": len(chunks), "graph_calls_required": len(chunks),
        "max_document_words": max(len(d["text"].split()) for d in docs),
        "max_chunks_per_document": max(Counter(c["movie_id"] for c in chunks).values()),
        "official_coqa_scorer": str(raw / "coqa-evaluate-v1.0.py"),
        "official_coqa_gold": str(raw / "coqa-dev-v1.0.json"),
    }
    destination = data / "sample_manifest.json"
    if destination.exists() and read_json(destination) != manifest:
        raise ValueError("frozen_cross_domain_manifest_mismatch")
    validate_raw_sources(data, manifest)
    for filename, value in (("public_samples.json", samples), ("gold.json", gold),
                            ("corpus.json", corpus), ("sample_manifest.json", manifest)):
        write_json(data / filename, value)
    write_json(index / "chunks.json", chunks)
    write_json(index / "corpus_manifest.json", {
        "protocol": PROTOCOL, "upstream_commit": UPSTREAM_COMMIT, "documents": len(docs),
        "chunks": len(chunks), "sample_sha256": digest(manifest),
        "embedding_model": "mxbai-embed-large", "embedding_text_limit": 500,
        "graph_model": "llama3:8b", "reranker": "bge-reranker-large", "initial_top_k": 10})
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
