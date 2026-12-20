import unittest

from src.models import CodeChunk
from src.retrieval.fusion import reciprocal_rank_fusion


def chunk(key):
    return CodeChunk(key, "repo", key + ".py", "python", "module", None, None, 1, 1, "x=1\n")


class FusionTests(unittest.TestCase):
    def test_two_rankings_merge_by_rank_not_raw_score(self):
        a, b, c = map(chunk, "abc")
        hits = reciprocal_rank_fusion([a, b], [b, c])
        self.assertEqual([h.chunk.chunk_id for h in hits], ["b", "a", "c"])
        self.assertAlmostEqual(hits[0].rrf_score, 1 / 62 + 1 / 61)
        self.assertEqual((hits[1].vector_rank, hits[1].lexical_rank), (1, None))

    def test_deduplication_does_not_add_votes(self):
        a = chunk("a")
        hits = reciprocal_rank_fusion([a, a], [])
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0].rrf_score, 1 / 61)

    def test_empty_rankings(self):
        self.assertEqual(reciprocal_rank_fusion([], []), [])


if __name__ == "__main__":
    unittest.main()
