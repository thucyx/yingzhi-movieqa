import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_dataset(data_dir):
    data_dir = Path(data_dir)
    movies = read_json(data_dir / "movies.json")
    qa = read_json(data_dir / "qa.json")
    splits = read_json(data_dir / "splits.json")
    ids = set()
    for q in qa:
        if q["qid"] in ids or len(q["answers"]) != 5:
            raise ValueError("Duplicate qid or non-five-option question")
        ids.add(q["qid"])
        split = q["qid"].split(":")[0]
        if q["imdb_key"] not in splits[split]:
            raise ValueError("Question/movie split mismatch")
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if set(splits[a]) & set(splits[b]):
            raise ValueError("Movie leakage across dataset splits")
    return movies, qa, splits


def public_question(q):
    """Deliberately allowlist fields: labels/alignment never enter model prompts."""
    return {k: q[k] for k in ("qid", "imdb_key", "question", "answers")}


def stratified_sample(qa, split, n, seed=20261210):
    """Round-robin shuffled movies. Selection never depends on answers or corpus coverage."""
    groups = defaultdict(list)
    for q in sorted(qa, key=lambda x: x["qid"]):
        if q["qid"].startswith(split + ":"):
            groups[q["imdb_key"]].append(q)
    rng = random.Random(seed)
    movie_ids = sorted(groups)
    rng.shuffle(movie_ids)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < n:
        changed = False
        for mid in movie_ids:
            if groups[mid] and len(selected) < n:
                selected.append(groups[mid].pop())
                changed = True
        if not changed:
            break
    return selected


def make_manifest(data_dir, n=200, seed=20261210):
    movies, qa, splits = load_dataset(data_dir)
    selected = stratified_sample(qa, "val", n, seed)
    return {
        "protocol": "movieqa-multisource-v2", "seed": seed, "sample_size": len(selected),
        "split": "val", "qids": [q["qid"] for q in selected],
        "sample_sha256": digest([public_question(q) for q in selected]),
        "input_sha256": {name: hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest() for name in ("qa.json", "movies.json", "splits.json")},
        "movie_count": len(movies), "qa_count": len(qa),
        "validation_movie_count": len(splits["val"]),
    }
