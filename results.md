# Results

Paper (19M from scratch, ProntoQA, 5 seeds): StepJEPA **98.6% ± 2.5**, w/o JEPA about 50%.

| run | kind | seed | epochs | best_valid | test | grok_epoch | steps | hours | code |
|---|---|---|---|---|---|---|---|---|---|
| seed0 | StepJEPA | 0 | 60/60 | 100.0% | 98.1% | 18 | 6.0 | 6.0 | pre-tracking |

grok_epoch = first epoch with validation accuracy of at least 90%. steps = average number of thoughts used.
