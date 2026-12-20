import json
import unittest

try:
    from movieqa.pipeline import Pipeline
except ModuleNotFoundError as exc:
    if exc.name != "langgraph":
        raise
    Pipeline = None


@unittest.skipIf(Pipeline is None, "Requires the existing server LangGraph environment")
class CrossDomainPipelineTests(unittest.TestCase):
    def test_movieqa_default_payload_unchanged(self):
        state = {"movie_title": "Film", "question": "Who?", "answers": ["A", "B"]}
        expected = {"movie": "Film", "question": "Who?", "options": [
            {"answer_index": 0, "text": "A"}, {"answer_index": 1, "text": "B"}], "conversation": []}
        self.assertEqual(Pipeline({}, None, None).answer_payload(state), expected)

    def test_cross_domain_initial_and_repair_use_resolved_question(self):
        pipeline = Pipeline({}, None, None)
        state = {"task_type": "coqa", "scope_label": "Passage 1", "movie_title": "Unused",
                 "question": "Where was he?", "resolved_question": "Where was Tom?", "method": "agent",
                 "history": [{"role": "user", "content": "I mean Tom."}], "answer": {"answer": "Paris"}}
        for correction in (None, "Check location"):
            payload = pipeline.answer_payload(state, correction)
            self.assertNotIn("movie", payload)
            self.assertEqual(payload["document"], "Passage 1")
            self.assertEqual(payload["question"], "Where was Tom?")
            self.assertEqual(payload["conversation"], [])
            self.assertIn("short phrase", payload["answer_format"])

    def test_pubmed_maybe_is_a_valid_answer_category(self):
        state = {"task_type": "pubmedqa", "scope_label": "Abstract 1", "movie_title": "Unused",
                 "question": "Does treatment help?", "answers": ["yes", "no", "maybe"]}
        payload = Pipeline({}, None, None).answer_payload(state)
        self.assertEqual(payload["options"][2], {"answer_index": 2, "text": "maybe"})
        self.assertIn("not abstention", payload["answer_format"])


if __name__ == "__main__":
    unittest.main()
