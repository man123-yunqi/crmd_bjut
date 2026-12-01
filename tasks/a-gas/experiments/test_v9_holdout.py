import unittest
from v9_time_holdout import split_rows


class HoldoutTests(unittest.TestCase):
    def test_sort_source_index_and_exclude_suffix(self):
        rows = [{"meta": {"source_index": i, "source_batch": 1}} for i in range(10, 0, -1)]
        fit, held = split_rows(rows)
        self.assertEqual([rows[i]["meta"]["source_index"] for i in fit], list(range(1, 9)))
        self.assertEqual([rows[i]["meta"]["source_index"] for i in held], [9, 10])
        self.assertFalse(set(fit) & set(held))

    def test_missing_duplicate_or_other_batch_rejected(self):
        for rows in ([{}, {}], [{"meta": {"source_index": 1, "source_batch": 1}}] * 2,
                     [{"meta": {"source_index": i, "source_batch": 2}} for i in range(10)]):
            with self.assertRaises(ValueError):
                split_rows(rows)
