import tempfile
import unittest
from pathlib import Path
from movieqa.providers import ModelError, ProviderClient


class CrossDomainBudgetTests(unittest.TestCase):
    def test_role_limit_is_enforced_in_same_transaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"state_dir": tmp, "providers": {"local": {"currency": "CNY", "input_per_million": 0, "output_per_million": 0}},
                   "authorization": {"enabled": True, "allowed_providers": ["local"], "max_calls": 4,
                                     "provider_max_calls": {"local": 4}, "role_max_calls": {"graph": 1}}}
            client = ProviderClient(cfg)
            client.reserve("local", "graph", {"messages": []})
            with self.assertRaisesRegex(ModelError, "role_call_budget_exhausted"):
                client.reserve("local", "graph", {"messages": []})
            client.reserve("local", "answerer", {"messages": []})
            with client.connection() as db:
                self.assertEqual(db.execute("select count(*) from calls").fetchone()[0], 2)

    def test_incremental_cost_does_not_reset_previous_spend(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"state_dir": tmp, "providers": {"kimi": {"currency": "CNY", "input_per_million": 0, "output_per_million": 1}},
                   "authorization": {"enabled": True, "allowed_providers": ["kimi"], "max_calls": 10,
                                     "starting_cost_by_currency": {"CNY": 299.999},
                                     "max_estimated_cost_by_currency": {"CNY": 300}}}
            with self.assertRaisesRegex(ModelError, "authorized_cost_budget_exhausted"):
                ProviderClient(cfg).reserve("kimi", "planner", {"messages": [], "max_tokens": 4096})


if __name__ == "__main__":
    unittest.main()
