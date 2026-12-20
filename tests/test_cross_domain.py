import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from movieqa.cross_domain import (COQA_SOURCES, PUBMED_LABELS, classification_metrics,
    formal_result_allowed, prediction, score_answer, select_coqa, select_pubmedqa,
    summarize_cross_domain, validate_samples, validate_cross_domain_paths, validate_raw_sources,
    PROTOCOL, SOURCE_FILES)


def coqa_fixture():
    stories = []
    for source in COQA_SOURCES:
        for index in range(10):
            story = {"id": source + str(index), "source": source,
                     "story": "Alice has a blue coat. Bob has a red coat.",
                     "questions": [{"turn_id": t, "input_text": "Who is she?" if t > 1 else "Who has a blue coat?"} for t in range(1, 5)],
                     "answers": [{"turn_id": t, "input_text": "CURRENT_SECRET_" + str(t), "span_start": 999} for t in range(1, 5)],
                     "additional_answers": {"0": [{"turn_id": t, "input_text": "Alice"} for t in range(1, 5)]}}
            if index == 9:
                for answer in story["additional_answers"]["0"]:
                    answer["input_text"] = "unknown"
            stories.append(story)
    return {"data": stories}


def pubmed_fixture():
    records, labels = {}, {}
    for label in PUBMED_LABELS:
        for i in range(30):
            pmid = label + str(i)
            records[pmid] = {"QUESTION": "Does treatment improve recovery?",
                             "CONTEXTS": ["We followed thirty patients.", "Recovery was recorded."],
                             "LABELS": ["METHODS", "RESULTS"], "LONG_ANSWER": "SECRET_CONCLUSION",
                             "final_decision": label, "UNTRUSTED_EXTRA": "MUST_NOT_ENTER_INPUT"}
            labels[pmid] = label
    return records, labels


class CrossDomainTests(unittest.TestCase):
    def test_coqa_independent_dialogues_full_history_and_no_current_answers(self):
        public, gold, docs, eligible = select_coqa(coqa_fixture())
        self.assertEqual(len(public), 40)
        self.assertEqual(len({p["scope_id"] for p in public}), 40)
        self.assertEqual(eligible, {source: 9 for source in COQA_SOURCES})
        for item in public:
            turn = item["turn_id"]
            self.assertEqual(len(item["history"]), 2 * (turn - 1))
            self.assertNotIn("CURRENT_SECRET_" + str(turn), str(item))
            self.assertEqual(gold[item["qid"]]["references"][0], "CURRENT_SECRET_" + str(turn))
            self.assertNotIn("span_start", str(item))
        self.assertNotIn("CURRENT_SECRET", str(docs))

    def test_sampling_is_frozen_and_order_independent(self):
        first = coqa_fixture()
        second = copy.deepcopy(first)
        second["data"].reverse()
        self.assertEqual(select_coqa(first), select_coqa(second))
        records, labels = pubmed_fixture()
        self.assertEqual(select_pubmedqa(records, labels), select_pubmedqa(records, dict(reversed(list(labels.items())))))

    def test_pubmed_uses_only_test_ids_and_allowlisted_evidence(self):
        records, labels = pubmed_fixture()
        records["not_in_test"] = dict(next(iter(records.values())))
        public, gold, docs, _ = select_pubmedqa(records, labels)
        self.assertEqual(len(public), 40)
        self.assertEqual({label: sum(v["label"] == label for v in gold.values()) for label in PUBMED_LABELS},
                         {"yes": 22, "no": 14, "maybe": 4})
        self.assertNotIn("SECRET_CONCLUSION", str(public) + str(docs))
        self.assertNotIn("MUST_NOT_ENTER_INPUT", str(public) + str(docs))
        self.assertNotIn("not_in_test", str(public))
        self.assertTrue(all(p["options"] == ["yes", "no", "maybe"] for p in public))

    def test_public_schema_rejects_accidental_label_field(self):
        a, ag, ad, _ = select_coqa(coqa_fixture())
        b, bg, bd, _ = select_pubmedqa(*pubmed_fixture())
        public, gold, docs = a + b, dict(ag, **bg), ad + bd
        validate_samples(public, gold, docs)
        public[0]["gold_answer"] = "leak"
        with self.assertRaisesRegex(ValueError, "unexpected_public_fields"):
            validate_samples(public, gold, docs)

    def test_insufficient_dialogues_stop_instead_of_changing_sampling(self):
        data = coqa_fixture()
        data["data"] = [s for s in data["data"] if s["id"] != "cnn0" and s["id"] != "cnn1"]
        with self.assertRaisesRegex(ValueError, "insufficient_coqa_dialogues:cnn"):
            select_coqa(data)

    def test_pubmed_requires_consistent_index_and_label(self):
        item = {"dataset": "pubmedqa"}
        self.assertEqual(prediction(item, {"answer_index": 2, "answer": "maybe"}), "maybe")
        self.assertEqual(prediction(item, {"answer_index": 0, "answer": "no"}), "")
        self.assertEqual(prediction(item, {"answer_index": True, "answer": "no"}), "")
        self.assertFalse(score_answer(item, None, {"label": "yes"})["correct"])

    def test_classification_macro_f1_fixed_three_classes(self):
        result = classification_metrics(["yes", "no", "maybe"], ["yes", "yes", ""])
        self.assertAlmostEqual(result["accuracy"], 1 / 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 9)
        perfect = classification_metrics(["yes", "no", "maybe"], ["yes", "no", "maybe"])
        self.assertEqual(perfect["macro_f1"], 1)

    def test_coqa_calls_official_per_turn_scorer(self):
        class Scorer:
            def compute_turn_score(self, sid, turn, value):
                self.args = (sid, turn, value)
                return {"em": .5, "f1": .75}
        scorer = Scorer()
        result = score_answer({"dataset": "coqa"}, {"answer_index": None, "answer": " Alice "},
                              {"story_id": "s1", "turn_id": 3}, scorer)
        self.assertEqual(scorer.args, ("s1", 3, "Alice"))
        self.assertEqual(result["f1"], .75)
        self.assertEqual(score_answer({"dataset": "coqa"}, None, {}, scorer)["f1"], 0)

    def test_only_infrastructure_errors_remain_pending(self):
        self.assertFalse(formal_result_allowed({"error": "provider_http_503", "calls": []}))
        self.assertFalse(formal_result_allowed({"error": "provider_http_401", "calls": []}))
        self.assertFalse(formal_result_allowed({"calls": [{"error": "ReadTimeout"}]}))
        self.assertTrue(formal_result_allowed({"error": "invalid_json_output", "calls": []}))
        with self.assertRaisesRegex(RuntimeError, "provider_call_budget_exhausted"):
            formal_result_allowed({"error": "provider_call_budget_exhausted"})

    def test_report_summary_keeps_repairs_out_of_first_answer_metrics(self):
        rows = []
        for method in ("kg2rag", "agent"):
            calls = [{"role": "answerer", "elapsed_s": 2, "input_tokens": 10,
                      "output_tokens": 3, "reasoning_tokens": 0}]
            if method == "agent":
                calls.append({"role": "repair", "elapsed_s": 20, "input_tokens": 100,
                              "output_tokens": 30, "reasoning_tokens": 0})
            rows.append({"qid": "coqa:s:2", "dataset": "coqa", "method": method,
                         "answer_status": "valid", "calls": calls,
                         "initial_score": {"prediction": "Alice", "em": 0, "f1": .5},
                         "final_score": {"prediction": "Alice", "em": 1 if method == "agent" else 0,
                                         "f1": 1 if method == "agent" else .5}})
        summary = summarize_cross_domain(rows, {}, [{"qid": "coqa:s:2", "dataset": "coqa"}])
        agent = summary["datasets"]["coqa"]["methods"]["agent"]
        self.assertEqual(agent["first_answer"], {"mean_request_s": 2, "mean_input_tokens": 10,
                                                "mean_output_tokens": 3, "measured_questions": 1})
        self.assertEqual(agent["final_metrics"]["f1"], 1)
        self.assertEqual(summary["paired"]["coqa"]["difference"], .5)

    def test_summary_requires_exact_unique_question_method_identities(self):
        sample = [{"qid": "coqa:s:2", "dataset": "coqa"}]
        row = {"qid": "coqa:s:2", "dataset": "coqa", "method": "kg2rag", "calls": [],
               "initial_score": {"em": 0, "f1": 0}, "final_score": {"em": 0, "f1": 0}}
        partial = summarize_cross_domain([row], {}, sample)
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["expected_records"], 2)
        complete = summarize_cross_domain([row, dict(row, method="agent")], {}, sample)
        self.assertTrue(complete["complete"])
        with self.assertRaisesRegex(ValueError, "duplicate_cross_domain_result"):
            summarize_cross_domain([row, row], {}, sample)
        with self.assertRaisesRegex(ValueError, "unexpected_cross_domain_result_identity"):
            summarize_cross_domain([row, dict(row, qid="coqa:other:2")], {}, sample)

    def test_planner_failure_does_not_lower_measured_first_answer_mean(self):
        sample = [{"qid": "coqa:s:2", "dataset": "coqa"}, {"qid": "coqa:t:2", "dataset": "coqa"}]
        row = {"qid": "coqa:s:2", "dataset": "coqa", "method": "agent",
               "calls": [{"role": "answerer", "elapsed_s": 2, "input_tokens": 10, "output_tokens": 3, "reasoning_tokens": 0}],
               "initial_score": {"em": 0, "f1": 0}, "final_score": {"em": 0, "f1": 0}}
        failed = dict(row, qid="coqa:t:2", calls=[{"role": "planner", "elapsed_s": 20,
                                                  "input_tokens": 100, "output_tokens": 30, "reasoning_tokens": 0}])
        baseline = [dict(row, method="kg2rag"), dict(row, method="kg2rag", qid="coqa:t:2")]
        report = summarize_cross_domain([row, failed] + baseline, {}, sample)
        first = report["datasets"]["coqa"]["methods"]["agent"]["first_answer"]
        self.assertEqual(first, {"mean_request_s": 2, "mean_input_tokens": 10,
                                 "mean_output_tokens": 3, "measured_questions": 1})
        self.assertEqual(report["datasets"]["coqa"]["efficiency_n"], 1)
        self.assertEqual(report["datasets"]["coqa"]["methods"]["kg2rag"]["first_answer"]["measured_questions"], 1)
        self.assertEqual(report["datasets"]["coqa"]["methods"]["agent"]["completed"], 2)
        self.assertEqual(report["datasets"]["coqa"]["methods"]["kg2rag"]["completed"], 2)
        empty = summarize_cross_domain([failed], {}, sample)["datasets"]["coqa"]["methods"]["agent"]["first_answer"]
        self.assertEqual(empty["measured_questions"], 0)
        self.assertIsNone(empty["mean_request_s"])
        self.assertIsNone(empty["mean_input_tokens"])

    def test_actual_first_answer_with_missing_usage_stays_unknown(self):
        sample = [{"qid": "coqa:s:2", "dataset": "coqa"}]
        row = {"qid": "coqa:s:2", "dataset": "coqa", "method": "agent",
               "calls": [{"role": "answerer", "elapsed_s": 2, "input_tokens": None, "output_tokens": 3, "reasoning_tokens": 0}],
               "initial_score": {"em": 0, "f1": 0}, "final_score": {"em": 0, "f1": 0}}
        first = summarize_cross_domain([row, dict(row, method="kg2rag")], {}, sample)["datasets"]["coqa"]["methods"]["agent"]["first_answer"]
        self.assertEqual(first["measured_questions"], 1)
        self.assertIsNone(first["mean_input_tokens"])
        self.assertEqual(first["mean_output_tokens"], 3)

    def test_prepare_rejects_movieqa_configuration_before_download_or_write(self):
        from tools import prepare_cross_domain
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            correct = {"protocol": PROTOCOL, "data_dir": str(root / "data" / "cross_domain_v1"),
                       "index_dir": str(root / "artifacts" / "index_cross_domain_v1")}
            self.assertEqual(validate_cross_domain_paths(correct),
                             ((root / "data" / "cross_domain_v1").resolve(),
                              (root / "artifacts" / "index_cross_domain_v1").resolve()))
            configs = [dict(correct, protocol="movieqa-official-resolved-v4"),
                       dict(correct, data_dir=str(root / "data")),
                       dict(correct, index_dir=str(root / "artifacts" / "index_official_v3")),
                       dict(correct, index_dir=str(root / "data" / "cross_domain_v1" / "index_cross_domain_v1")),
                       dict(correct, data_dir=str(root / "artifacts" / "index_cross_domain_v1" / "cross_domain_v1"))]
            for cfg in configs:
                with self.subTest(cfg=cfg), patch.object(prepare_cross_domain, "read_json", return_value=cfg), \
                     patch.object(prepare_cross_domain, "download_sources") as download, \
                     patch.object(prepare_cross_domain, "write_json") as write, \
                     patch("sys.argv", ["prepare_cross_domain.py", "--download"]):
                    with self.assertRaises(ValueError):
                        prepare_cross_domain.main()
                    download.assert_not_called()
                    write.assert_not_called()

    def test_every_frozen_raw_source_is_checked_before_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "cross_domain_v1"
            raw = data / "raw"
            raw.mkdir(parents=True)
            hashes = {}
            for name in SOURCE_FILES:
                content = ("test fixture " + name).encode()
                (raw / name).write_bytes(content)
                hashes[name] = hashlib.sha256(content).hexdigest()
            manifest = {"source_sha256": hashes, "official_coqa_scorer": str(raw / "coqa-evaluate-v1.0.py"),
                        "official_coqa_gold": str(raw / "coqa-dev-v1.0.json")}
            validate_raw_sources(data, manifest)
            for name in SOURCE_FILES:
                original = (raw / name).read_bytes()
                (raw / name).write_bytes(b"modified")
                with self.subTest(source=name), self.assertRaisesRegex(ValueError, "source_hash_mismatch"):
                    validate_raw_sources(data, manifest)
                (raw / name).write_bytes(original)
            for field in ("official_coqa_scorer", "official_coqa_gold"):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "scorer_path_invalid"):
                    validate_raw_sources(data, dict(manifest, **{field: str(Path(temp) / "outside.py")}))
            with self.assertRaisesRegex(ValueError, "source_manifest_fields"):
                validate_raw_sources(data, dict(manifest, source_sha256={"../outside": "x"}))


if __name__ == "__main__":
    unittest.main()
