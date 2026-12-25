import unittest
from pathlib import Path

from backend.predictor import SentimentPredictor


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = SentimentPredictor()

    def test_predicts_one_review(self):
        result = self.predictor.predict_one("This movie was wonderful and entertaining.")
        self.assertIn(result["sentiment"], {"Positive", "Negative", "Neutral"})
        self.assertAlmostEqual(sum(result["scores"].values()), 1.0, places=7)

    def test_empty_review_is_rejected(self):
        with self.assertRaises(ValueError):
            self.predictor.predict_one("   ")

    def test_bulk_keeps_invalid_row(self):
        results = self.predictor.predict_many(["A review", "", "Another review"])
        self.assertEqual(len(results), 3)
        self.assertEqual(results[1]["sentiment"], "Invalid")


if __name__ == "__main__":
    unittest.main()
