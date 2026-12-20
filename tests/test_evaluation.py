import unittest
from src.models import CodeChunk
from src.evaluation.metrics import score
from evaluate import windows

class EvaluationTests(unittest.TestCase):
    def test_partial_overlap_and_wrong_file_do_not_count(self):
        gold=[dict(file_path='a.py',start_line=5,end_line=7)]
        partial=CodeChunk('1','r','a.py','python','fallback',None,None,1,6,'')
        wrong=CodeChunk('2','r','b.py','python','fallback',None,None,1,10,'')
        correct=CodeChunk('3','r','a.py','python','fallback',None,None,4,8,'')
        metrics=score([partial,wrong,correct],gold)
        self.assertEqual(metrics['hit@1'],0)
        self.assertEqual(metrics['hit@3'],1)
        self.assertEqual(metrics['mrr@10'],1/3)

    def test_windows_cover_tail_preserve_text_and_overlap(self):
        source=''.join(f'x={i}\r\n' for i in range(113))
        chunks=windows('r','a.py',source)
        self.assertEqual([(c.start_line,c.end_line) for c in chunks],[(1,50),(41,90),(81,113)])
        self.assertEqual(chunks[-1].content,''.join(source.splitlines(keepends=True)[80:]))
        with self.assertRaises(ValueError):
            windows('r','a.py',source,10,10)
