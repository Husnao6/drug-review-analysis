# Drug Review Analysis

CMP4507 Text Mining course project.

Team: Hüsna Öçmaz, Yavuz Selim Vurgun, Lena Tonsi, Sevil Begüm Gürcan

This project analyzes patient reviews from Drugs.com and looks at two questions:

1. **Rating vs. text (Q1).** Some reviews give a rating that doesn't fit the text, like 1/10 on a review that praises the drug. Can these reviews be found automatically? They are called "inconsistent" rather than "fake", since there is no way of knowing whether a reviewer was being deceptive.
2. **Conditions and side effects (Q2).** Can the condition (depression, acne, pain, ...) be predicted from the review text alone? And if the reviews are clustered without labels, do the clusters line up with the conditions and show common side effects?

## Main findings

About 40% of the raw reviews are duplicates. Drugs.com lists the same review under the brand name and the generic name, so it was scraped twice. The duplicates are removed before splitting, otherwise the same text can end up in both the training and the test set.

**Q1.** Reviews are labelled automatically with VADER sentiment plus the rating, as planned in the project proposal. This rule flags 20.8% of polar reviews as inconsistent. On 249 test reviews annotated with a written rule (does the text's opinion of the drug clearly contradict the rating?), only 4 are real contradictions. Weighted over the whole test set, about 0.6% of reviews are truly inconsistent and the rule's precision is about 3%. Patients describe their illness in very negative words ("my depression was unbearable") even when they are happy with the drug, and a sentiment lexicon cannot tell the two apart. The "stronger" model from the proposal looks almost perfect (ROC-AUC 0.994), but only because it receives the same inputs the label is built from.

**Q2.** A tuned TF-IDF + LinearSVC classifier reaches 0.821 accuracy and 0.820 macro-F1 on 10 balanced conditions. Most errors are between conditions that really overlap, mainly Obesity vs. Weight Loss and Anxiety / Depression / Bipolar. Without any labels, NMF topics recover a good part of the condition structure (NMI 0.57, ARI 0.50). NMF on side-effect sentences only gives themes such as drowsiness, nausea/headache, dry mouth and appetite loss, and their share differs between conditions in ways that fit the drugs used.

The full write-up is in the project report.

## Files

| File | Description |
|---|---|
| `Q1_inconsistency_detection_v2.ipynb` | Q1: automatic labels, models A/B/C, evaluation on the annotated reviews |
| `Q2_condition_classification_clustering_v2.ipynb` | Q2: condition classification, K-Means / NMF clustering, side-effect themes |
| `text_mining_project-2.ipynb` | First Q1 attempt, kept for reference only. It used a Hugging Face copy of the data and did not remove duplicates, so its numbers are not the final ones |
| `gold_new_labeled.csv` | 150 annotated test reviews for Q1 (column `human_label`) |
| `gold_extra_labeled.csv` | 99 additional annotated low-rated reviews for Q1 |
| `kappa_to_label.csv` | 100 of the annotated reviews, left blank for an independent second labelling (agreement check) |
| `kappa_labeled.csv` | The same 100 reviews with the second labelling (column `teammate_label`) |
| `data/` | The original UCI files (`drugsComTrain_raw.tsv`, `drugsComTest_raw.tsv`) |

Both notebooks load and clean the data the same way, so their numbers can be compared.

## Running the notebooks

The notebooks were run with Python 3.12 and scikit-learn 1.9. Required packages:

```
pip install pandas numpy scipy scikit-learn vaderSentiment tqdm matplotlib seaborn jupyter
```

Open either notebook from the repository folder and run all cells. The data is read from `data/`; if the folder is missing, the first cells download it from UCI. The random seed is 42 in all experiments.

The Q1 notebook takes a few minutes on a laptop, mostly for VADER and the logistic regressions.

Agreement check for Q1: the `teammate_label` column of `kappa_to_label.csv` was filled with 0 or 1 without looking at the existing labels and saved as `kappa_labeled.csv`; the Q1 notebook prints Cohen's kappa in section 9. Result: the two labellings agree on all 100 reviews (Cohen's kappa = 1.0; 98 consistent, 2 inconsistent). This is limited evidence: it rests on only 2 positive cases, and the two low-rated contradictions from the extra sample are not part of the check.

## Data

UCI Drug Review Dataset (Drugs.com), UCI id 462, CC BY 4.0:
https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com

F. Gräßer, S. Kallumadi, H. Malberg, S. Zaunseder. Aspect-Based Sentiment Analysis of Drug Reviews Applying Cross-Domain and Cross-Data Learning. Proc. International Conference on Digital Health, 2018.

## Use of AI tools

The 249 annotated labels for Q1 were produced by an LLM following the written annotation rule, and so was the second labelling of 100 of them used for the kappa check. An AI assistant also helped draft the report. AI was also used to debug and clean up parts of the code and to polish the writing.
