import unittest
from movieqa.multisource import MovieMatcher,document,assemble
from movieqa.metrics import role_metrics

class MultiSourceTests(unittest.TestCase):
    def setUp(self):
        self.movie={'imdb_key':'tt1','name':'One','year':'2000'}
    def doc(self,source,text):return document(self.movie,source,'record','plot',text,{'url':'https://example.org/'+source})
    def test_different_sources_never_overwrite(self):
        a=self.doc('mpst','Alice gives Bob a key.')
        b=self.doc('wikipedia','Bob uses the key to escape.')
        corpus,chunks=assemble([a,b])
        self.assertEqual(len(corpus['documents']),2)
        self.assertEqual(len(corpus['movies'][0]['document_ids']),2)
        self.assertEqual(len({c['id'] for c in chunks}),2)
        self.assertIn('Alice gives Bob a key.',str(chunks))
        self.assertIn('Bob uses the key to escape.',str(chunks))
    def test_identical_text_keeps_all_origins_and_is_idempotent(self):
        a=self.doc('mpst','Alice gives Bob a key.')
        b=self.doc('wikipedia','Alice gives Bob a key.')
        corpus,chunks=assemble([a,b,a])
        self.assertEqual(len(corpus['documents']),2)
        self.assertEqual(len(chunks),1)
        self.assertEqual({r['source_id'] for r in chunks[0]['sources']},{'mpst','wikipedia'})
        self.assertEqual(assemble([b,a]),(corpus,chunks))
    def test_alias_ambiguity_and_remake_years(self):
        movies=[self.movie,{'imdb_key':'tt2','name':'Two','year':'2000'},{'imdb_key':'tt3','name':'One','year':'2010'}]
        matcher=MovieMatcher(movies,{'tt1':['Common'],'tt2':['Common']})
        self.assertIsNone(matcher.match('Common',2000))
        self.assertEqual(matcher.match('One',2000),'tt1')
        self.assertEqual(matcher.match('One',2010),'tt3')
    def test_answerer_includes_repairs_excludes_same_provider_helpers(self):
        calls=[{'provider':'local','role':role,'elapsed_s':sec,'input_tokens':10,'output_tokens':5,'reasoning_tokens':0} for role,sec in [('planner',2),('answerer',3),('verifier',4),('repair',5)]]
        m=role_metrics([{'calls':calls}])
        self.assertEqual(m['answerer_total']['calls'],2)
        self.assertEqual(m['answerer_total']['request_elapsed_s'],8)
        self.assertEqual(m['answerer_total']['input_tokens'],20)
        self.assertEqual(m['system_models']['request_elapsed_s'],14)
    def test_missing_tokens_are_not_zero_measurements(self):
        calls=[{'role':'answerer','elapsed_s':2,'input_tokens':None,'output_tokens':None}]
        m=role_metrics([{'calls':calls}])['answerer_total']
        self.assertIsNone(m['input_tokens'])
        self.assertIsNone(m['mean_output_tokens_per_question'])
        self.assertEqual(m['missing_input_tokens_calls'],1)

if __name__=='__main__':unittest.main()
