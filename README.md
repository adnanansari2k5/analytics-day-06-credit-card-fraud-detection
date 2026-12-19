# Day 06 · Credit card fraud detection

How much more fraud can a team find if it doubles its review capacity?

**100 extra reviews found 31 more simulated fraud cases and added 69 false alerts.** The table shows the highest-scoring transactions from a holdout of 10,000, including 161 fraud cases.

| Reviews | Caught | False alerts | Missed | Precision | Recall |
|---:|---:|---:|---:|---:|---:|
| 50 | 46 | 4 | 115 | 92.0% | 28.6% |
| 100 | 76 | 24 | 85 | 76.0% | 47.2% |
| 200 | 107 | 93 | 54 | 53.5% | 66.5% |

At 100 reviews, random selection would catch 1.61 cases on average. Marking everything legitimate would score 98.39% accuracy while missing all 161 cases. Precision measures the fraction of alerts that are fraud. Recall measures the fraction of fraud cases flagged.

## Reproduce

Use a fresh Python 3.11 environment in the repository root.

```sh
python -m pip install numpy==2.3.5 scikit-learn==1.8.0
python -m unittest -v fraud
python fraud.py
```

[The script](fraud.py) generates 30,000 fictional transactions in memory with seed 6. It fits a standard scaler and logistic regression on the first 20,000 rows only, then ranks the remaining rows by estimated risk. The tests cover input shape, ranking, zero fraud and invalid capacity.

## Interpretation and limits

The simulation samples labels first and then generates overlapping distributions for log amount, recent transaction count and new-device status. No real payment or personal records are used. Both splits follow the same assumptions, so the results cannot predict performance on real transactions or changing fraud patterns. Choosing a review capacity would also require review costs and losses per missed case.

**Exercise** · Add 150 to the review budgets and compare the additional cases found per 50 reviews across both intervals.
