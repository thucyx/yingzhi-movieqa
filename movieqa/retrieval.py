"""Movie-scoped hybrid retrieval and a KG²RAG-inspired, provenance-preserving adapter.

This is a MovieQA adaptation, not an exact reproduction of the HotpotQA paper.
Changes: E5 + BM25 RRF, movie-scoped entities, capped expansion, deterministic MST
traversal and relevance ordering instead of the upstream BGE cross-encoder.
"""
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

from .data import read_json


STOPWORDS = set("a an the and or to of in on at is are was were be been being do does did what why who how when where which with for from by as it its this that then than he she they him her his their them you i we".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def split_chunks(text, movie_id, title, source, max_words=160):
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])|\n+", text)
    groups, current, count = [], [], 0
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and count + len(sentence.split()) > max_words:
            groups.append(" ".join(current))
            current, count = [], 0
        # Break unusually long sentences to keep all providers within the same input budget.
        words = sentence.split()
        while len(words) > max_words:
            if current:
                groups.append(" ".join(current))
                current, count = [], 0
            groups.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if words:
            current.append(" ".join(words))
            count += len(words)
    if current:
        groups.append(" ".join(current))
    return [{"id": f"{movie_id}:p{i:03d}", "movie_id": movie_id, "title": title, "order": i, "text": t, "source": source} for i, t in enumerate(groups)]


class Retriever:
    def __init__(self, config, query_encoder=None):
        self.config = config
        root = Path(config["index_dir"])
        self.chunks = read_json(root / "chunks.json") if (root / "chunks.json").exists() else []
        self.by_id = {c["id"]: c for c in self.chunks}
        self.positions = {c["id"]: i for i, c in enumerate(self.chunks)}
        self.by_movie = defaultdict(list)
        self.terms = {}
        for chunk in self.chunks:
            self.by_movie[chunk["movie_id"]].append(chunk["id"])
            self.terms[chunk["id"]] = Counter(tokenize(chunk["text"]))
        self.embeddings = np.load(root / "embeddings.npy", mmap_mode="r") if (root / "embeddings.npy").exists() else None
        if self.embeddings is not None and len(self.embeddings) != len(self.chunks):
            raise ValueError("Embedding/chunk alignment mismatch")
        self.query_encoder = query_encoder
        self.query_cache = {}
        if (root / "queries.json").exists() and (root / "queries.npy").exists():
            vectors = np.load(root / "queries.npy", mmap_mode="r")
            self.query_cache = dict(zip(read_json(root / "queries.json"), vectors))
        self.graph = nx.MultiGraph()
        self.chunk_entities = defaultdict(set)
        triples = read_json(root / "triples.json") if (root / "triples.json").exists() else []
        for t in triples:
            source = self.by_id.get(t.get("source_id"))
            if not source or not t.get("quote") or t["quote"].casefold() not in source["text"].casefold():
                continue
            a = (source["movie_id"], t["head"].strip().casefold())
            b = (source["movie_id"], t["tail"].strip().casefold())
            if not a[1] or not b[1] or a == b:
                continue
            self.graph.add_edge(a, b, source_id=source["id"], relation=t["relation"], quote=t["quote"])
            self.chunk_entities[source["id"]].update((a, b))

    def lexical_scores(self, question, ids):
        query = Counter(tokenize(question))
        df = Counter(t for cid in ids for t in self.terms[cid])
        avg = sum(sum(self.terms[c].values()) for c in ids) / max(1, len(ids))
        scores = {}
        for cid in ids:
            terms = self.terms[cid]
            length = sum(terms.values())
            score = 0.0
            for token in query:
                tf = terms.get(token, 0)
                if tf:
                    idf = math.log(1 + (len(ids) - df[token] + 0.5) / (df[token] + 0.5))
                    score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / max(avg, 1)))
            scores[cid] = score
        return scores

    def rank(self, question, ids, method="hybrid_rag"):
        scores = self.lexical_scores(question, ids)
        lexical = sorted(ids, key=lambda x: (-scores[x], x))
        vector = self.query_cache.get(question)
        if vector is None and self.query_encoder is not None:
            vector = np.asarray(self.query_encoder(question), dtype=np.float32)
        use_dense = self.embeddings is not None and vector is not None and method != "bm25"
        if not use_dense:
            return lexical, scores, "bm25"
        rows = np.asarray([self.positions[c] for c in ids])
        sim = np.asarray(self.embeddings[rows]) @ vector
        dense = [ids[i] for i in np.argsort(-sim, kind="stable")]
        rrf = defaultdict(float)
        for ranking in (lexical, dense):
            for i, cid in enumerate(ranking):
                rrf[cid] += 1 / (60 + i + 1)
        return sorted(ids, key=lambda x: (-rrf[x], x)), dict(rrf), "bm25+e5_rrf"

    def retrieve(self, question, movie_id, method="kg2rag"):
        started = time.perf_counter()
        ids = self.by_movie.get(movie_id, [])
        trace = {"movie_id": movie_id, "method": method, "corpus_chunks": len(ids), "graph_edges": 0}
        if not ids or method == "closed_book":
            return [], {**trace, "elapsed_s": time.perf_counter() - started, "status": "no_corpus" if not ids else "disabled"}
        ranking, scores, backend = self.rank(question, ids, method)
        trace["retrieval_backend"] = backend
        seeds = ranking[:self.config.get("seed_chunks", 4)]
        trace["seed_ids"] = seeds
        candidate_ids = set(seeds)
        ordered = ranking
        links = []
        if method == "kg2rag":
            active = set().union(*(self.chunk_entities[c] for c in seeds))
            frontier = set(active)
            for _ in range(self.config.get("graph_hops", 1)):
                next_frontier = set()
                for node in sorted(frontier):
                    for _, neighbor, attr in self.graph.edges(node, data=True):
                        candidate_ids.add(attr["source_id"])
                        next_frontier.add(neighbor)
                frontier = next_frontier - active
                active |= next_frontier
            # Keep expansion bounded and relevant before constructing the evidence subgraph.
            candidate_ids = set(sorted(candidate_ids, key=lambda c: (-scores.get(c, 0), c))[:32])
            sub = nx.MultiGraph()
            for a, b, attr in self.graph.edges(data=True):
                if attr["source_id"] in candidate_ids:
                    sub.add_edge(a, b, **attr, weight=scores.get(attr["source_id"], 0))
            trace["graph_edges"] = sub.number_of_edges()
            groups = []
            for nodes in nx.connected_components(sub):
                tree = nx.maximum_spanning_tree(sub.subgraph(nodes), weight="weight")
                root = max(sorted(nodes), key=lambda node: sum(d["weight"] for _, _, d in tree.edges(node, data=True)))
                group = []
                for a, b in nx.dfs_edges(tree, source=root):
                    attr = max(tree.get_edge_data(a, b).values(), key=lambda x: x["weight"])
                    if attr["source_id"] not in group:
                        group.append(attr["source_id"])
                    links.append({"head": a[1], "tail": b[1], "relation": attr["relation"], "source_id": attr["source_id"]})
                if group:
                    groups.append(group)
            groups.sort(key=lambda g: (-sum(scores.get(c, 0) for c in g) / len(g), g[0]))
            ordered = list(dict.fromkeys(c for group in groups for c in group))
            # Ungraphed but relevant passages must not disappear because extraction failed.
            ordered += [c for c in ranking if c not in ordered]
        selected, words = [], 0
        for cid in ordered:
            chunk = self.by_id[cid]
            count = len(chunk["text"].split())
            if words + count > self.config.get("max_evidence_words", 1800):
                continue
            selected.append({**chunk, "score": float(scores.get(cid, 0)), "is_seed": cid in seeds})
            words += count
            if len(selected) >= self.config.get("max_chunks", 8):
                break
        trace.update({"selected_ids": [c["id"] for c in selected], "expanded_candidates": len(candidate_ids), "word_count": words, "links": links[:30], "elapsed_s": time.perf_counter() - started, "status": "complete"})
        return selected, trace
