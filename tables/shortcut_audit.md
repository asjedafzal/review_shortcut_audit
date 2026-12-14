**Shortcut Reliance Score by benchmark and intervention**

| benchmark | detector | measure | raw_AUROC | ablated_AUROC | SRS | n |
|---|---|---|---|---|---|---|
| ours | probe | probe_first12 | 0.941 | -- | -- | 10784 |
| ours | probe | probe_char_ngram | 0.978 | -- | -- | 10784 |
| ours | probe | probe_surface | 0.869 | -- | -- | 10784 |
| ours | tfidf_lr | length_matched | 0.974 | 0.972 | 0.002 | 2682 |
| ours | tfidf_lr | style_neutral | 0.974 | 0.974 | -0.000 | 10784 |
| ours | tfidf_lr | function_words_only | 0.974 | 0.853 | 0.121 | 10784 |
| ours | tfidf_lr | hotel_masked | 0.944 | 0.925 | 0.019 | 720 |
| ours | roberta | length_matched | 0.991 | 0.989 | 0.002 | 2682 |
| ours | roberta | style_neutral | 0.991 | 0.974 | 0.017 | 10784 |
| ours | roberta | function_words_only | 0.991 | 0.782 | 0.209 | 10784 |
| ours | roberta | hotel_masked | 0.969 | 0.954 | 0.016 | 720 |
| opspam | probe | probe_first12 | 0.843 | -- | -- | 478 |
| opspam | probe | probe_char_ngram | 0.960 | -- | -- | 478 |
| opspam | probe | probe_surface | 0.750 | -- | -- | 478 |
| opspam | tfidf_lr | length_matched | 0.965 | 0.967 | -0.002 | 416 |
| opspam | tfidf_lr | style_neutral | 0.965 | 0.964 | 0.001 | 478 |
| opspam | tfidf_lr | function_words_only | 0.965 | 0.783 | 0.182 | 478 |
| opspam | tfidf_lr | hotel_masked | 0.965 | 0.951 | 0.014 | 478 |
| opspam | roberta | length_matched | 0.930 | 0.934 | -0.004 | 416 |
| opspam | roberta | style_neutral | 0.930 | 0.927 | 0.003 | 478 |
| opspam | roberta | function_words_only | 0.930 | 0.780 | 0.151 | 478 |
| opspam | roberta | hotel_masked | 0.930 | 0.916 | 0.014 | 478 |
| hc3 | probe | probe_first12 | 0.928 | -- | -- | 1785 |
| hc3 | probe | probe_char_ngram | 0.997 | -- | -- | 1785 |
| hc3 | probe | probe_surface | 0.933 | -- | -- | 1785 |
| hc3 | tfidf_lr | length_matched | 0.993 | 0.989 | 0.004 | 822 |
| hc3 | tfidf_lr | style_neutral | 0.993 | 0.993 | 0.000 | 1785 |
| hc3 | tfidf_lr | function_words_only | 0.993 | 0.958 | 0.035 | 1785 |
| hc3 | roberta | length_matched | 1.000 | 1.000 | -0.000 | 822 |
| hc3 | roberta | style_neutral | 1.000 | 0.995 | 0.005 | 1785 |
| hc3 | roberta | function_words_only | 1.000 | 0.963 | 0.037 | 1785 |
