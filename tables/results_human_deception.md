**Human-written deception against genuine reviews, no machine text**

| set | detector | n_pos | n_neg | AUROC | AUROC_lo | AUROC_hi | AUPRC | MacroF1 | FPR@95TPR | TPR@1%FPR | DetectionRate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary_hotels | tfidf_lr | 201 | 240 | 0.874 | 0.829 | 0.916 | 0.860 | 0.762 | 0.496 | 0.274 | 0.841 |
| primary_hotels | roberta | 201 | 240 | 0.928 | 0.907 | 0.949 | 0.913 | 0.849 | 0.315 | 0.317 | 0.799 |
| primary_hotels | binoculars | 201 | 240 | 0.574 | 0.550 | 0.599 | 0.574 | 0.533 | 0.975 | 0.075 | 0.259 |
| primary_hotels | fastdetect | 201 | 240 | 0.572 | 0.545 | 0.598 | 0.557 | 0.543 | 0.950 | 0.035 | 0.363 |
