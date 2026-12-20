"""Frozen, label-isolated CoQA and PubMedQA transfer evaluation helpers."""
import importlib.util
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

from .data import digest

PROTOCOL = "cross-domain-v1"
SEED = 20261213
COQA_SOURCES = ("mctest", "gutenberg", "race", "cnn", "wikipedia")
PUBMED_LABELS = ("yes", "no", "maybe")
PUBMED_COUNTS = {"yes": 22, "no": 14, "maybe": 4}
SOURCE_FILES = ("coqa-dev-v1.0.json", "coqa-evaluate-v1.0.py", "ori_pqal.json", "test_ground_truth.json")
PUBLIC_FIELDS = {"qid", "dataset", "scope_id", "scope_label", "question", "history",
                 "options", "source", "source_record_id", "turn_id"}
AUTH_ERRORS = ("authorized_", "provider_call_budget", "run_not_authorized",
               "stopped_by_user", "authorization_expired", "role_call_budget")


def validate_cross_domain_paths(config):
    """Reject MovieQA/config mistakes before a preparer creates or overwrites anything."""
    if config.get("protocol") != PROTOCOL:
        raise ValueError("cross_domain_config_protocol_required")
    data = Path(config["data_dir"]).resolve()
    index = Path(config["index_dir"]).resolve()
    if data.name != "cross_domain_v1" or index.name != "index_cross_domain_v1":
        raise ValueError("cross_domain_dedicated_paths_required")
    if data == index or data.is_relative_to(index) or index.is_relative_to(data):
        raise ValueError("cross_domain_paths_overlap")
    raw = data / "raw"
    if raw.resolve() != raw:
        raise ValueError("cross_domain_raw_path_redirected")
    return data, index


def validate_raw_sources(data, manifest):
    """Verify every frozen source and constrain scorer/gold execution to this dataset."""
    data = Path(data).resolve()
    raw = data / "raw"
    if raw.resolve() != raw:
        raise ValueError("cross_domain_raw_path_redirected")
    hashes = manifest.get("source_sha256", {})
    if set(hashes) != set(SOURCE_FILES):
        raise ValueError("cross_domain_source_manifest_fields")
    for name in SOURCE_FILES:
        path = raw / name
        if path.resolve() != path or not path.is_file():
            raise ValueError("cross_domain_source_path_invalid:" + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError("cross_domain_source_hash_mismatch:" + name)
    for field, name in (("official_coqa_scorer", "coqa-evaluate-v1.0.py"),
                        ("official_coqa_gold", "coqa-dev-v1.0.json")):
        candidate = Path(manifest.get(field, "")).resolve()
        if candidate != raw / name:
            raise ValueError("cross_domain_scorer_path_invalid:" + field)


def coqa_references(story, turn):
    refs = [a["input_text"] for a in story["answers"] if int(a["turn_id"]) == turn]
    for answers in story.get("additional_answers", {}).values():
        refs.extend(a["input_text"] for a in answers if int(a["turn_id"]) == turn)
    return refs


def _document(dataset, record_id, source, text, url):
    scope = dataset + ":" + str(record_id)
    title = ("CoQA " + source + " passage " if dataset == "coqa" else "PubMed abstract ") + str(record_id)
    provenance = {"dataset": dataset, "url": url, "record_id": str(record_id)}
    return {"doc_id": scope, "movie_id": scope, "scope_id": scope, "title": title,
            "source_id": dataset, "source_record_id": str(record_id),
            "kind": "passage" if dataset == "coqa" else "abstract",
            "text": text, "source": provenance}


def select_coqa(data, seed=SEED, per_source=8):
    """One answerable turn per independent dialogue; no model-result filtering."""
    groups = defaultdict(list)
    seen = set()
    for story in data["data"]:
        sid = str(story["id"])
        if sid in seen:
            raise ValueError("duplicate_coqa_story")
        seen.add(sid)
        if story["source"] not in COQA_SOURCES:
            continue
        questions = {int(q["turn_id"]): q for q in story["questions"]}
        answers = {int(a["turn_id"]): a for a in story["answers"]}
        eligible = []
        for turn in (2, 3, 4):
            refs = coqa_references(story, turn)
            if (turn in questions and refs and all(isinstance(a, str) and a.strip()
                    and a.strip().lower() != "unknown" for a in refs)
                    and all(t in questions and t in answers for t in range(1, turn))):
                eligible.append(turn)
        if eligible and isinstance(story.get("story"), str) and story["story"].strip():
            groups[story["source"]].append((story, eligible))
    rng = random.Random(seed)
    public, gold, documents = [], {}, []
    for source in COQA_SOURCES:
        candidates = sorted(groups[source], key=lambda p: str(p[0]["id"]))
        if len(candidates) < per_source:
            raise ValueError("insufficient_coqa_dialogues:" + source)
        chosen = rng.sample(candidates, per_source)
        for story, eligible in chosen:
            turn = rng.choice(eligible)
            sid = str(story["id"])
            questions = {int(q["turn_id"]): q["input_text"] for q in story["questions"]}
            answers = {int(a["turn_id"]): a["input_text"] for a in story["answers"]}
            history = []
            for earlier in range(1, turn):
                history.extend([{"role": "user", "content": questions[earlier]},
                                {"role": "assistant", "content": answers[earlier]}])
            qid = f"coqa:{sid}:{turn}"
            doc = _document("coqa", sid, source, story["story"],
                            "https://nlp.stanford.edu/data/coqa/coqa-dev-v1.0.json")
            public.append({"qid": qid, "dataset": "coqa", "scope_id": doc["movie_id"],
                           "scope_label": doc["title"], "question": questions[turn],
                           "history": history, "options": [], "source": source,
                           "source_record_id": sid, "turn_id": turn})
            gold[qid] = {"dataset": "coqa", "story_id": sid, "turn_id": turn,
                         "references": coqa_references(story, turn)}
            documents.append(doc)
    return public, gold, documents, {s: len(groups[s]) for s in COQA_SOURCES}


def select_pubmedqa(labeled, test_labels, seed=SEED, counts=None):
    counts = PUBMED_COUNTS if counts is None else counts
    groups = defaultdict(list)
    for pmid, label in sorted(test_labels.items()):
        if label not in PUBMED_LABELS:
            raise ValueError("invalid_pubmed_test_label")
        record = labeled[str(pmid)]
        if record.get("final_decision") != label:
            raise ValueError("pubmed_label_mismatch:" + str(pmid))
        groups[label].append(str(pmid))
    rng = random.Random(seed)
    public, gold, documents = [], {}, []
    for label in PUBMED_LABELS:
        if len(groups[label]) < counts[label]:
            raise ValueError("insufficient_pubmed_class:" + label)
        for pmid in rng.sample(sorted(groups[label]), counts[label]):
            record = labeled[pmid]
            contexts = record["CONTEXTS"]
            labels = record.get("LABELS", [])
            if not isinstance(contexts, list) or not contexts or not all(isinstance(t, str) and t.strip() for t in contexts):
                raise ValueError("invalid_pubmed_contexts:" + pmid)
            if labels and (len(labels) != len(contexts) or not all(isinstance(t, str) for t in labels)):
                raise ValueError("invalid_pubmed_section_labels:" + pmid)
            text = "\n\n".join((labels[i] + ":\n" if labels else "") + paragraph
                               for i, paragraph in enumerate(contexts))
            doc = _document("pubmedqa", pmid, "expert_labeled_test", text,
                            "https://github.com/pubmedqa/pubmedqa/blob/master/data/ori_pqal.json")
            qid = "pubmedqa:" + pmid
            public.append({"qid": qid, "dataset": "pubmedqa", "scope_id": doc["movie_id"],
                           "scope_label": doc["title"], "question": record["QUESTION"],
                           "history": [], "options": list(PUBMED_LABELS),
                           "source": "expert_labeled_test", "source_record_id": pmid, "turn_id": None})
            gold[qid] = {"dataset": "pubmedqa", "label": label}
            documents.append(doc)
    return public, gold, documents, {label: len(groups[label]) for label in PUBMED_LABELS}


def validate_samples(samples, gold, documents, expected=80):
    if len(samples) != expected or len({s["qid"] for s in samples}) != expected:
        raise ValueError("cross_domain_sample_count")
    if set(gold) != {s["qid"] for s in samples}:
        raise ValueError("cross_domain_gold_alignment")
    docs = {d["scope_id"]: d for d in documents}
    if len(docs) != expected or len(documents) != expected:
        raise ValueError("one_document_per_independent_sample_required")
    for item in samples:
        if set(item) != PUBLIC_FIELDS:
            raise ValueError("unexpected_public_fields")
        if not isinstance(item["question"], str) or not item["question"].strip():
            raise ValueError("empty_question")
        if item["scope_id"] not in docs or not docs[item["scope_id"]]["text"].strip():
            raise ValueError("missing_evidence")
        if len(item["history"]) > 6:
            raise ValueError("history_exceeds_fixed_window")
        for i, message in enumerate(item["history"]):
            if set(message) != {"role", "content"} or message["role"] != ("user" if i % 2 == 0 else "assistant"):
                raise ValueError("invalid_history")
        if item["dataset"] == "coqa":
            if item["turn_id"] not in (2, 3, 4) or len(item["history"]) != 2 * (item["turn_id"] - 1) or item["options"]:
                raise ValueError("invalid_coqa_input")
        elif item["dataset"] == "pubmedqa":
            if item["options"] != list(PUBMED_LABELS) or item["history"]:
                raise ValueError("invalid_pubmed_input")
        else:
            raise ValueError("unsupported_dataset")


def load_coqa_evaluator(script, gold_path):
    spec = importlib.util.spec_from_file_location("coqa_official_evaluator", str(script))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CoQAEvaluator(str(gold_path))


def prediction(item, answer):
    if not isinstance(answer, dict):
        return ""
    if item["dataset"] == "coqa":
        return answer.get("answer", "").strip() if answer.get("answer_index") is None else ""
    index = answer.get("answer_index")
    if type(index) is not int or not 0 <= index < 3:
        return ""
    value = answer.get("answer", "").strip().lower()
    return value if value == PUBMED_LABELS[index] else ""


def score_answer(item, answer, gold, coqa_evaluator=None):
    value = prediction(item, answer)
    if item["dataset"] == "coqa":
        if not value:
            return {"prediction": "", "em": 0.0, "f1": 0.0}
        if coqa_evaluator is None:
            raise ValueError("official_coqa_evaluator_required")
        score = coqa_evaluator.compute_turn_score(gold["story_id"], gold["turn_id"], value)
        return {"prediction": value, "em": float(score["em"]), "f1": float(score["f1"])}
    return {"prediction": value, "correct": bool(value and value == gold["label"])}


def classification_metrics(gold, predicted):
    if len(gold) != len(predicted) or not gold:
        raise ValueError("invalid_classification_alignment")
    per_class = {}
    for label in PUBMED_LABELS:
        tp = sum(a == label and b == label for a, b in zip(gold, predicted))
        fp = sum(a != label and b == label for a, b in zip(gold, predicted))
        fn = sum(a == label and b != label for a, b in zip(gold, predicted))
        per_class[label] = {"support": gold.count(label), "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}
    return {"accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(gold),
            "macro_f1": sum(v["f1"] for v in per_class.values()) / 3,
            "per_class": per_class}


def infrastructure_error(error):
    return bool(error and (error.startswith(("provider_transport_", "provider_http_"))
                or error in {"URLError", "TimeoutError", "ReadTimeout", "ReadTimeoutError", "ConnectError",
                             "ConnectTimeout", "ConnectionError", "RemoteProtocolError", "ReadError",
                             "provider_unavailable", "missing_api_key"}))


def formal_result_allowed(result):
    errors = [result.get("error")] + [c.get("error") for c in result.get("calls", [])]
    for error in errors:
        if error and error.startswith(AUTH_ERRORS):
            raise RuntimeError(error)
    return not any(infrastructure_error(error) for error in errors)


def summarize_cross_domain(rows, gold, expected_samples=None):
    from .metrics import role_metrics
    expected_samples = expected_samples if expected_samples is not None else [
        {"qid": qid, "dataset": value["dataset"]} for qid, value in gold.items()]
    expected_qids = {item["qid"]: item["dataset"] for item in expected_samples}
    if len(expected_qids) != len(expected_samples):
        raise ValueError("duplicate_expected_cross_domain_sample")
    expected = {(qid, method) for qid in expected_qids for method in ("kg2rag", "agent")}
    seen = set()
    for row in rows:
        identity = (row["qid"], row["method"])
        if identity in seen:
            raise ValueError("duplicate_cross_domain_result")
        if identity not in expected or row["dataset"] != expected_qids[row["qid"]]:
            raise ValueError("unexpected_cross_domain_result_identity")
        seen.add(identity)
    paired_measured = {}
    for dataset in ("coqa", "pubmedqa"):
        with_first = {
            method: {r["qid"] for r in rows if r["dataset"] == dataset and r["method"] == method
                     and any(c.get("role") == "answerer" for c in r.get("calls", []))}
            for method in ("kg2rag", "agent")}
        paired_measured[dataset] = with_first["kg2rag"] & with_first["agent"]
    groups = {}
    for dataset in ("coqa", "pubmedqa"):
        for method in ("kg2rag", "agent"):
            selected = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            if not selected:
                continue
            initial = [r["initial_score"] for r in selected]
            final = [r["final_score"] for r in selected]
            if dataset == "coqa":
                initial_metrics = {k: sum(r[k] for r in initial) / len(initial) for k in ("em", "f1")}
                final_metrics = {k: sum(r[k] for r in final) / len(final) for k in ("em", "f1")}
            else:
                labels = [gold[r["qid"]]["label"] for r in selected]
                initial_metrics = classification_metrics(labels, [r["prediction"] for r in initial])
                final_metrics = classification_metrics(labels, [r["prediction"] for r in final])
            metrics = role_metrics(selected)
            measured = [row for row in selected if row["qid"] in paired_measured[dataset]]
            first_metrics = role_metrics(measured)["answerer_initial"]
            if any(c.get("elapsed_s") is None for row in measured for c in row.get("calls", []) if c.get("role") == "answerer"):
                first_metrics["mean_request_s_per_question"] = None
            first_metrics["measured_questions"] = len(measured)
            groups[dataset + "/" + method] = {
                "dataset": dataset, "method": method, "n": len(selected),
                "initial": initial_metrics, "final": final_metrics,
                "first_answer": first_metrics, "role_metrics": metrics,
                "valid_answers": sum(r.get("answer_status") == "valid" for r in selected),
                "revision_counts": dict(Counter(r.get("revision_count", 0) for r in selected)),
                "retrieval": {"mean_candidate_chunks": sum(r.get("retrieval", {}).get("corpus_chunks", 0) for r in selected) / len(selected),
                              "mean_selected_chunks": sum(len(r.get("retrieval", {}).get("selected_ids", [])) for r in selected) / len(selected)},
            }
    paired = {}
    for dataset in ("coqa", "pubmedqa"):
        base = {r["qid"]: r for r in rows if r["dataset"] == dataset and r["method"] == "kg2rag"}
        agent = {r["qid"]: r for r in rows if r["dataset"] == dataset and r["method"] == "agent"}
        if base and base.keys() == agent.keys():
            metric = "f1" if dataset == "coqa" else "correct"
            changes = [float(agent[q]["final_score"][metric]) - float(base[q]["final_score"][metric]) for q in sorted(base)]
            paired[dataset] = {"n": len(changes), "metric": metric, "difference": sum(changes) / len(changes),
                               "improved": sum(d > 0 for d in changes), "declined": sum(d < 0 for d in changes),
                               "unchanged": sum(d == 0 for d in changes)}
    datasets = {}
    for dataset in ("coqa", "pubmedqa"):
        methods = {}
        for method in ("kg2rag", "agent"):
            group = groups.get(dataset + "/" + method)
            if group is None:
                continue
            first = group["first_answer"]
            methods[method] = {
                "completed": group["n"], "valid_answers": group["valid_answers"],
                "final_metrics": group["final"], "initial_metrics": group["initial"],
                "first_answer": {"mean_request_s": first["mean_request_s_per_question"],
                                 "mean_input_tokens": first["mean_input_tokens_per_question"],
                                 "mean_output_tokens": first["mean_output_tokens_per_question"],
                                 "measured_questions": first["measured_questions"]},
                "revision_counts": group["revision_counts"], "retrieval": group["retrieval"],
            }
        datasets[dataset] = {"sample_size": sum(d == dataset for d in expected_qids.values()),
                             "efficiency_n": len(paired_measured[dataset]), "methods": methods}
    return {"protocol": PROTOCOL, "seed": SEED, "records": len(rows), "groups": groups,
            "complete": seen == expected, "expected_records": len(expected),
            "datasets": datasets, "paired": paired,
            "primary_efficiency_scope": "first Llama answer only; repairs excluded; full billing retained"}
