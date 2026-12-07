# Findings

## What I did

I generated the practice batch (1,500 transactions, 30 planted anomalies in `is_injected`), built X from amount,
hour, items and distance_km only, and fitted an Isolation Forest (200 trees, contamination 0.02, seed 42). I checked
the flags against the answer key, tried contamination 0.05, plotted them on two PCA components of the
standardized features and compared medians.

## Results

- Contamination 0.02 flags 30 rows: all 30 planted, 0 false alarms.
- Contamination 0.05 flags 75 rows: the 30 planted plus 45 false alarms.
- PC1 explains 70.1% of the variance, PC2 19.2% (89.3% together). Flagged rows sit far from the normal cloud on PC1
  (7.45 to 14.40 against -1.55 to 1.48).
- Median flagged vs normal: amount 3329.355 vs 300.39, hour 3 vs 15, items 27 vs 3, distance 44.8 vs 8.0 km.

## Contamination recommendation

Use 0.02. Its 30 flags fit the capacity of about 40 reviews, and here every flag was a planted anomaly. 0.05 flags
75, almost twice the capacity, and 45 (60%) are false alarms, with no extra planted row caught. Both models
rank rows identically, so spare slots can go to the next lowest scores.

## Limits

A flag means unusual, not proven fraud. The 2D PCA plot shows only 89.3% of the variance and can hide differences.
The results are exploratory and were validated against planted anomalies, which real data would not have.

## Claim check

Numbers from `run_output.txt`.

| # | Claim about the flagged transactions | Column | Number from the output | Verdict |
|---|---|---|---|---|
| 1 | Their amounts are much larger than normal | amount | median 3329.355 vs 300.390 (11.08 times) | SUPPORTED |
| 2 | They typically happen at night | hour | median 3.0 vs 15.0 | SUPPORTED |
| 3 | They contain more items | items | median 27.0 vs 3.0 | SUPPORTED |
| 4 | They are delivered much further away | distance_km | median 44.8 vs 8.0 (5.60 times) | SUPPORTED |
| 5 | They are the largest amounts in the batch | amount | a median (3329.355) describes the typical flagged row, not every row; not used above | NOT SUPPORTED |
| 6 | Every flag at 0.02 is a planted anomaly | is_injected (check only) | crosstab: 30 flagged with is_injected = 1, 0 with is_injected = 0 | SUPPORTED |

Removed claims:

- "They are fraud": no column shows fraud.
- "They come from new customers": there is no customer column.
