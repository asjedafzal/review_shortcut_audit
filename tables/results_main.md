**Main benchmark, paired test rows**

| set | detector | n_pos | n_neg | AUROC | AUROC_lo | AUROC_hi | AUPRC | MacroF1 | FPR@95TPR | TPR@1%FPR | DetectionRate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full_test_paired | tfidf_lr | 1665 | 1425 | 0.973 | 0.966 | 0.979 | 0.980 | 0.910 | 0.159 | 0.778 | 0.939 |
| full_test_paired | roberta | 1665 | 1425 | 0.989 | 0.986 | 0.992 | 0.992 | 0.951 | 0.047 | 0.858 | 0.947 |
| full_test_paired | binoculars | 1665 | 1425 | 0.729 | 0.706 | 0.754 | 0.787 | 0.661 | 0.886 | 0.175 | 0.527 |
| full_test_paired | fastdetect | 1665 | 1425 | 0.731 | 0.705 | 0.758 | 0.789 | 0.667 | 0.857 | 0.195 | 0.584 |
