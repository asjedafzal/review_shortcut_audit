**Cross-benchmark transfer AUROC**

| train_on | test_on | detector | AUROC | shares_rows_with_training |
|---|---|---|---|---|
| ours | ours | tfidf_lr | 0.974 | False |
| ours | ours | roberta | 0.991 | False |
| ours | opspam | tfidf_lr | 0.959 | True |
| ours | opspam | roberta | 0.958 | True |
| ours | hc3 | tfidf_lr | 0.699 | False |
| ours | hc3 | roberta | 0.971 | False |
| opspam | ours | tfidf_lr | 0.747 | True |
| opspam | ours | roberta | 0.914 | True |
| opspam | opspam | tfidf_lr | 0.965 | False |
| opspam | opspam | roberta | 0.930 | False |
| opspam | hc3 | tfidf_lr | 0.506 | False |
| opspam | hc3 | roberta | 0.938 | False |
| hc3 | ours | tfidf_lr | 0.705 | False |
| hc3 | ours | roberta | 0.910 | False |
| hc3 | opspam | tfidf_lr | 0.573 | False |
| hc3 | opspam | roberta | 0.765 | False |
| hc3 | hc3 | tfidf_lr | 0.993 | False |
| hc3 | hc3 | roberta | 1.000 | False |
