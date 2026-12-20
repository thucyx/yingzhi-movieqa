import unittest
from movieqa.batch import bounded_results


class BatchTests(unittest.TestCase):
    def test_failure_does_not_dispatch_remaining_batch(self):
        seen=[]
        def work(item):
            seen.append(item)
            if item==2:raise RuntimeError('pause')
            return item
        with self.assertRaisesRegex(RuntimeError,'pause'):
            list(bounded_results(work,range(100),workers=1))
        self.assertEqual(seen,[0,1,2])

    def test_each_item_is_returned_once(self):
        self.assertEqual(sorted(bounded_results(lambda x:x*x,range(10),workers=3)),[x*x for x in range(10)])


if __name__=='__main__':unittest.main()
