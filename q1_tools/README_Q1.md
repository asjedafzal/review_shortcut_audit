# Q1 tools: what to do, in order

## 1. Commercial reviews (1_generate_commercial.py)
1. Get an API key from each provider you will use. Check current prices and terms about publishing outputs.
2. On Kaggle: new notebook, internet on. Add Input: dataset_mt.csv and the previous run's output (it holds release/benchmark.csv).
3. Add-ons > Secrets: add OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY (only the ones you use).
4. Paste the script into a cell. Run once with DRY_RUN = True (free).
5. Put in the model IDs, delete unused providers, set DRY_RUN = False and PER_LEVEL = 5. Read the reviews.
6. Set PER_LEVEL = 300 and run. If it stops, run again in the same session; finished rows are skipped.
7. Download ext_commercial.csv.

You need at least 2 providers for L3 (one model paraphrases another). Three is better.
These prompts were written from the description of L0, L1 and L3, not copied from your original code.
If you still have the original prompts, use those, or report the difference in the paper.

## 2. Human editing (2_edit_study.py)
Ask your supervisor about ethics approval BEFORE giving anyone a sheet.
1. Install Python from python.org, then in a terminal: pip install pandas
2. Put ext_commercial.csv next to the script. Run: python 2_edit_study.py make
3. Give each editor one sheet_editorN.csv. They fill the "edited" column only. Save as CSV UTF-8.
4. Put the filled sheets back and run: python 2_edit_study.py collect

Rules for editors:
- light: fix wording or add small personal touches; change roughly 1 word in 10 or fewer.
- heavy: rewrite in your own style, reorder and add or remove details; change roughly half or more.
- Keep the product and the opinion the same. Do not use any AI tool.

Also give the finished ext_edited.csv to the notebook with Add Input.

## 3. Literature search (3_screening.py)
1. Write down BEFORE searching: question, databases, search string, dates, include and exclude rules.
   Starting string: ("fake review*" OR "deceptive review*" OR "opinion spam") AND ("large language model*" OR "machine-generated" OR "AI-generated") AND (detect*)
2. Search Scopus, Web of Science, IEEE Xplore, ACM and ACL Anthology. Note the date and hit count for each.
3. Import each result set into Zotero (free), then export each as CSV into a folder called exports/, one file per database.
4. python 3_screening.py merge
5. Two people fill reviewer_A.csv and reviewer_B.csv separately (include or exclude, with a reason).
6. python 3_screening.py compare, then agree on disagreements.csv together.
7. Read the full text of what remains and record why each one is dropped. Report the counts in a PRISMA 2020 flow diagram.

## Then
Attach ext_commercial.csv and ext_edited.csv to the experiment notebook and run it again.
