import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from movieqa.data import public_question, stratified_sample, write_json
from movieqa.metrics import paired_comparison, summarize
from movieqa.pipeline import Pipeline
from movieqa.interactive import InteractivePipeline, dialogue_config
from movieqa.providers import ModelError, ProviderClient
from movieqa.retrieval import Retriever


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.config = {"state_dir": str(root / 'state'), "index_dir": str(root / 'index'), "seed_chunks": 1, "max_chunks": 2, "max_evidence_words": 100, "graph_hops": 1, "providers": {"local": {"model": "test", "base_url": "http://127.0.0.1:9999/v1", "enabled": True, "max_tokens": 1024, "input_per_million": 0, "output_per_million": 0, "currency": "CNY"}}, "roles": {"planner": "local", "answerer": "local", "verifier": "local"}, "authorization": {"enabled": True, "max_calls": 10, "allowed_providers": ["local"]}}
        chunks = [{"id": "film1:p000", "movie_id": "film1", "title": "One", "order": 0, "text": "Alice helps Bob escape because she trusts him.", "source": "fixture"}, {"id": "film1:p001", "movie_id": "film1", "title": "One", "order": 1, "text": "Bob gives Alice a key to the safe.", "source": "fixture"}, {"id": "film2:p000", "movie_id": "film2", "title": "Two", "order": 0, "text": "Alice lives on Mars.", "source": "fixture"}]
        write_json(root / 'index/chunks.json', chunks)
        write_json(root / 'index/triples.json', [{"head": "Alice", "relation": "trusts", "tail": "Bob", "source_id": "film1:p000", "quote": "Alice helps Bob escape because she trusts him."}, {"head": "Alice", "relation": "lives on", "tail": "Mars", "source_id": "film2:p000", "quote": "Alice lives on Mars."}, {"head": "Bob", "relation": "has", "tail": "invented", "source_id": "film1:p001", "quote": "not in the source"}])

    def tearDown(self):
        self.tmp.cleanup()

    def test_labels_never_enter_public_fields_or_sampling(self):
        records = [{"qid": f"val:{i}", "imdb_key": str(i % 3), "question": str(i), "answers": ["a"] * 5, "correct_index": i % 5, "plot_alignment": [1]} for i in range(30)]
        selected = [r['qid'] for r in stratified_sample(records, 'val', 12)]
        for r in records:
            r['correct_index'] = 4
        self.assertEqual(selected, [r['qid'] for r in stratified_sample(records, 'val', 12)])
        self.assertEqual(set(public_question(records[0])), {'qid', 'imdb_key', 'question', 'answers'})

    def test_movie_isolation_and_quote_validation(self):
        retriever = Retriever(self.config)
        evidence, trace = retriever.retrieve('Where does Alice live?', 'film1', 'kg2rag')
        self.assertTrue(all(c['movie_id'] == 'film1' for c in evidence))
        self.assertEqual(retriever.graph.number_of_edges(), 2)
        self.assertNotIn('invented', str(trace))

    def test_authorization_stop_and_call_limits(self):
        client = ProviderClient(self.config)
        self.config['authorization']['enabled'] = False
        with self.assertRaisesRegex(ModelError, 'run_not_authorized'):
            client.reserve('local', 'answerer', {'messages': []})
        self.config['authorization'].update(enabled=True, max_calls=1)
        client.reserve('local', 'answerer', {'messages': []})
        with self.assertRaisesRegex(ModelError, 'call_budget'):
            client.reserve('local', 'answerer', {'messages': []})
        (Path(self.config['state_dir'])/'STOP').touch()
        with self.assertRaisesRegex(ModelError, 'stopped_by_user'):
            client.reserve('local', 'answerer', {'messages': []})

    def test_cost_reservation_stops_before_request(self):
        self.config['providers']['local'].update(input_per_million=100, output_per_million=100)
        self.config['authorization']['max_estimated_cost_by_currency'] = {'CNY': 0.01}
        with self.assertRaisesRegex(ModelError, 'cost_budget'):
            ProviderClient(self.config).reserve('local', 'answerer', {'messages': [], 'max_tokens': 1024})

    def test_previous_spend_is_carried_after_old_logs_are_removed(self):
        self.config['providers']['local'].update(input_per_million=1,output_per_million=1)
        self.config['authorization'].update(max_estimated_cost_by_currency={'CNY':10},starting_cost_by_currency={'CNY':10})
        with self.assertRaisesRegex(ModelError,'cost_budget'):
            ProviderClient(self.config).reserve('local','answerer',{'messages':[],'max_tokens':10})

    def test_thinking_budget_is_not_shrunk_by_planner_role(self):
        self.config['providers']['local'].update(extra_body={'enable_thinking': True, 'thinking_budget': 2048}, max_tokens=4096, token_limit_parameter='max_completion_tokens')
        raw = {'choices': [{'finish_reason': 'stop', 'message': {'content': '{"query":"Alice"}'}}], 'usage': {'prompt_tokens': 5, 'completion_tokens': 8}}
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(raw).encode())) as mocked:
            record = ProviderClient(self.config).call('local', [{'role': 'user', 'content': 'x'}], 'planner', max_tokens=512)
        payload = json.loads(mocked.call_args.args[0].data)
        self.assertEqual(payload['max_completion_tokens'], 4096)
        self.assertEqual(payload['thinking_budget'], 2048)
        self.assertEqual(record['status'], 'complete')

    def test_agent_hard_limit_and_repair_path(self):
        class Fake:
            def __init__(self): self.roles = []
            def call(self, provider, messages, role, max_tokens=None):
                self.roles.append(role)
                objects = {'planner': {'query': 'Why does Alice help Bob?'}, 'answerer': {'answer_index': 0, 'answer': 'She trusts him.', 'citations': ['film1:p000']}, 'verifier': {'support_status': 'partial', 'needs_revision': True, 'feedback': 'Cite the trust statement'}, 'repair': {'answer_index': 0, 'answer': 'Because she trusts Bob.', 'citations': ['film1:p000']}}
                assert 'correct_index' not in json.dumps(messages)
                return {'id': str(len(self.roles)), 'status': 'complete', 'object': objects[role], 'provider': provider, 'role': role, 'elapsed_s': .01, 'input_tokens': 10, 'output_tokens': 10}
        fake = Fake()
        result = Pipeline(self.config, Retriever(self.config), fake).run('Why does Alice help Bob?', 'film1', 'One', answers=['trust', 'hate', 'money', 'fear', 'duty'], method='agent')
        self.assertEqual(fake.roles, ['planner', 'answerer', 'verifier', 'repair', 'verifier', 'repair', 'verifier', 'repair', 'verifier'])
        self.assertEqual(result['model_call_count'], 9)
        self.assertEqual(result['status'], 'complete')

    def test_native_meter_records_usage_without_rewriting_response(self):
        client = ProviderClient(self.config)
        response = type('NativeResponse', (), {'text':'original text', 'raw':{'prompt_eval_count':123,'eval_count':17,'done_reason':'stop'}})()
        record, returned = client.record_native('exact upstream prompt', lambda: response, 'answerer')
        self.assertIs(returned, response)
        self.assertEqual(record['text'], 'original text')
        self.assertEqual((record['input_tokens'], record['output_tokens']), (123,17))
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(json.loads((client.log_dir/(record['id']+'.json')).read_text())['request']['messages'][0]['content'], 'exact upstream prompt')

    def test_failure_denominators_and_paired_identity(self):
        rows = [{'qid':'v:1','imdb_key':'a','gold_index':0,'status':'complete','correct':True,'elapsed_s':1}, {'qid':'v:2','imdb_key':'b','gold_index':0,'status':'error','correct':False,'elapsed_s':2}]
        result = summarize(rows)
        self.assertEqual(result['accuracy_all'], .5)
        self.assertEqual(result['accuracy_completed'], 1)
        self.assertEqual(result['completion_rate'], .5)
        with self.assertRaises(ValueError):
            paired_comparison(rows, rows[:1])

    def test_open_dialogue_contract_preserves_benchmark_messages(self):
        state = {'movie_title': 'One', 'question': 'Why?', 'answers': ['a'] * 5, 'evidence': []}
        base = Pipeline(self.config, None, None)
        interactive = InteractivePipeline(self.config, None, None)
        self.assertEqual(base.answer_messages(state), interactive.answer_messages(state))
        state['answers'] = []
        messages = interactive.answer_messages(state)
        self.assertIn('Set answer_index to JSON null', messages[0]['content'])
        self.assertEqual(json.loads(messages[1]['content'])['options'], [])
        self.config['providers']['qwen'] = {'extra_body': {'enable_thinking': True}}
        web_config = dialogue_config(self.config)
        self.assertNotIn('response_format', self.config['providers']['qwen']['extra_body'])
        self.assertEqual(web_config['providers']['qwen']['extra_body']['response_format'], {'type': 'json_object'})


if __name__ == '__main__':
    unittest.main()
