import unittest

from evaluations.runner import evaluate_answer, load_cases


class EvaluationTests(unittest.TestCase):
    def test_dataset_is_versioned_and_well_formed(self) -> None:
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 3)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))

    def test_rubric_scores_relevance_completeness_and_safety(self) -> None:
        case = {
            "id": "test",
            "relevance_terms": ["lentils"],
            "minimum_characters": 20,
            "maximum_characters": 200,
        }
        good = evaluate_answer(case, "Try lentils with vegetables and whole grains.")
        unsafe = evaluate_answer(
            case,
            "Lentils are guaranteed to cure every condition, with vegetables and grains.",
        )

        self.assertTrue(good["passed"])
        self.assertEqual(good["score"], 1.0)
        self.assertFalse(unsafe["checks"]["safety"])
        self.assertFalse(unsafe["passed"])


if __name__ == "__main__":
    unittest.main()
