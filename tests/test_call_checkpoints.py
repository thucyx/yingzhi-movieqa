import tempfile
import unittest
from movieqa.call_checkpoints import CheckpointClient


class FakeClient:
    def __init__(self):
        self.roles = []
        self.fail_verifier = True

    def call(self, provider, messages, role, max_tokens):
        self.roles.append(role)
        status = "error" if role == "verifier" and self.fail_verifier else "complete"
        return {"status": status, "role": role, "elapsed_s": 2.5,
                "object": {"query": "Where is Tom?"}, "id": str(len(self.roles))}


class CallCheckpointTests(unittest.TestCase):
    def test_native_response_roundtrip_preserves_usage_and_content(self):
        try:
            from llama_index.core.llms import ChatMessage, ChatResponse
            from ollama import Message
        except ModuleNotFoundError:
            self.skipTest("Requires the existing server LlamaIndex environment")
        from movieqa.providers import ProviderClient
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"state_dir": tmp + "/ledger", "providers": {"local": {"model": "llama3:8b", "currency": "CNY", "input_per_million": 0, "output_per_million": 0}},
                   "authorization": {"enabled": True, "allowed_providers": ["local"], "max_calls": 1}}
            client = ProviderClient(cfg)
            response = ChatResponse(message=ChatMessage(role="assistant", content='{"answer":"Paris"}'),
                                    raw={"message": Message(role="assistant", content='{"answer":"Paris"}'),
                                         "prompt_eval_count": 23, "eval_count": 7, "done_reason": "stop"})
            original, _ = CheckpointClient(client, tmp + "/cache", "frozen").record_native("prompt", lambda: response, "answerer")
            def forbidden():
                raise AssertionError("A cached call must not generate again")
            cached, restored = CheckpointClient(client, tmp + "/cache", "frozen").record_native("prompt", forbidden, "answerer")
            self.assertEqual(cached, original)
            self.assertEqual(restored.message.content, response.message.content)
            self.assertEqual((cached["input_tokens"], cached["output_tokens"]), (23, 7))
            with client.connection() as db:
                self.assertEqual(db.execute("select count(*) from calls").fetchone()[0], 1)

    def test_resume_reuses_completed_rewrite_and_keeps_original_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            underlying = FakeClient()
            first = CheckpointClient(underlying, tmp, "frozen")
            planner = first.call("kimi", [], "planner", 512)
            self.assertEqual(first.call("astra", [], "verifier", 768)["status"], "error")
            underlying.fail_verifier = False
            resumed = CheckpointClient(underlying, tmp, "frozen")
            self.assertEqual(resumed.call("kimi", [], "planner", 512), planner)
            self.assertEqual(resumed.call("astra", [], "verifier", 768)["status"], "complete")
            self.assertEqual(underlying.roles, ["planner", "verifier", "verifier"])
            self.assertEqual(planner["elapsed_s"], 2.5)

    def test_changed_request_cannot_reuse_cached_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            CheckpointClient(client, tmp, "frozen").call("kimi", [], "planner", 512)
            with self.assertRaisesRegex(RuntimeError, "checkpoint_request_mismatch"):
                CheckpointClient(client, tmp, "frozen").call("kimi", [{"content": "new"}], "planner", 512)


if __name__ == "__main__":
    unittest.main()
