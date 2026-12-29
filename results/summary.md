| Arm | Accuracy (%) | Input tokens per task | Output tokens per task | Steps | Tool calls |
|---|---|---|---|---|---|
| noplan | 36.7 | 619 | 36 | 4.2 | 3.2 |
| plan2 | 58.3 | 800 | 88 | 4.4 | 3.4 |
| plan5 | 53.3 | 643 | 91 | 3.6 | 2.6 |
| plan15 | 60.0 | 765 | 145 | 3.4 | 2.4 |

Validity gate: noplan accuracy 36.7% (required 20% to 90%): **passed**

Confirmatory (Holm over 3)

| Contrast | Estimate | 95% CI | p (Holm) | Confirmed? |
|---|---|---|---|---|
| C1 input-token reduction plan5 vs noplan (>= 10%) | -11.7 pp | [-27.8, +2.7] | 1 | no |
| C2 accuracy plan5 - noplan (> -3.0 pp) | +16.7 pp | [+6.7, +26.7] | 0 | yes |
| C3 accuracy plan15 - plan5 (< +5.0 pp) | +6.7 pp | [-16.7, +33.3] | 1 | no |

H1 (gate, C1, C2 and C3): **not supported**

Exploratory (uncorrected), accuracy difference (pp) and token ratio against noplan

| Arm | Accuracy - noplan (pp) | Input tokens / noplan |
|---|---|---|
| plan2 | +21.7 | 1.29 |
| plan5 | +16.7 | 1.04 |
| plan15 | +23.3 | 1.24 |

By task type, accuracy (%)

| Type | noplan | plan2 | plan5 | plan15 |
|---|---|---|---|---|
| total | 13 | 33 | 40 | 33 |
| cheapest | 73 | 87 | 73 | 87 |
| instock | 60 | 67 | 73 | 47 |
| diff | 0 | 47 | 27 | 73 |
