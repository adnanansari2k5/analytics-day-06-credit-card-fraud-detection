"""Day 06. Compare review budgets on synthetic card transactions."""
import unittest
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def simulate(seed=6):
    rng = np.random.default_rng(seed)
    n = 30000
    fraud = rng.random(n) < .015
    # Overlapping distributions for three fictional signals.
    amount = rng.lognormal(6 + 1.3 * fraud, .85)
    recent_count = rng.poisson(1.2 + 3 * fraud)
    new_device = rng.random(n) < (.08 + .54 * fraud)
    return np.column_stack((np.log(amount), recent_count, new_device)), fraud


def evaluate(labels, scores, budget):
    if len(scores) != len(labels) or not 0 < budget <= len(labels):
        raise ValueError("Invalid score count or review budget")
    selected = np.argsort(-scores, kind="stable")[:budget]
    hits = int(labels[selected].sum())
    positives = int(labels.sum())
    return hits, budget - hits, positives - hits, hits / budget, hits / positives if positives else 0


def run():
    x, y = simulate()
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(x[:20000], y[:20000])
    scores = model.predict_proba(x[20000:])[:, 1]
    print("Reviews | Caught | False alerts | Missed | Precision | Recall")
    for k in (50, 100, 200):
        tp, fp, fn, precision, recall = evaluate(y[20000:], scores, k)
        print(f"{k} | {tp} | {fp} | {fn} | {precision:.1%} | {recall:.1%}")


class Tests(unittest.TestCase):
    def test_sample(self):
        x, y = simulate()
        self.assertEqual(x.shape, (30000, 3))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(0 < y.mean() < .05)

    def test_ranking(self):
        result = evaluate(np.array([1, 0, 1]), np.array([.1, .8, .9]), 2)
        self.assertEqual(result, (1, 1, 1, .5, .5))

    def test_no_fraud(self):
        self.assertEqual(evaluate(np.zeros(3), np.ones(3), 2), (0, 2, 0, 0, 0))

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            evaluate(np.ones(2), np.ones(2), 3)


if __name__ == "__main__":
    run()
