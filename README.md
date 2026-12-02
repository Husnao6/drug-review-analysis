# Drug Review Analysis

CMP4507 Text Mining course project.

Team: Hüsna Öçmaz, Yavuz Selim Vurgun, Lena Tonsi, Sevil Begüm Gürcan

We work with patient reviews from Drugs.com and look at two questions:

1. **Rating vs. text (Q1).** Some reviews give a rating that doesn't fit what the person wrote, like 1/10 on a review that praises the drug. Can we find these reviews automatically? We call them "inconsistent" rather than "fake", since we have no way of knowing if someone was being deceptive.
2. **Conditions and side effects (Q2).** Can we predict the condition (depression, acne, pain, ...) from the review text alone? And if we cluster the reviews without labels, do the clusters line up with the conditions and show common side effects?

## What we found

Before anything else: about 40% of the raw reviews are duplicates. Drugs.com lists the same review under the brand name and the generic name, so it got scraped twice. We remove them before splitting, otherwise the same text can end up in both train and test.

**Q1.** We labelled reviews automatically with VADER sentiment plus the rating, as planned in our proposal. This rule flags about 21% of reviews as inconsistent. When we annotated 249 test reviews with a written rule (does the text's opinion of the drug clearly contradict the rating?), only 4 were real contradictions, so the rule is right only about 3% of the time. The problem is that patients describe their illness in very negative words ("my depression was unbearable") even when they love the drug, and a sentiment lexicon can't tell the two apart. The "stronger" model from the proposal looks almost perfect (ROC-AUC 0.994), but only because it is given the same inputs the label was built from.

**Q2.** A tuned TF-IDF + LinearSVC classifier gets 0.821 accuracy and 0.820 macro-F1 on 10 balanced conditions. Most mistakes are between conditions that really overlap, mainly Obesity vs. Weight Loss and Anxiety / Depression / Bipolar. Without any labels, NMF topics recover a good part of the condition structure (NMI 0.57, ARI 0.50). Running NMF only on side-effect sentences gives themes like drowsiness, nausea/headache, dry mouth and appetite loss, and they differ between conditions in ways that make sense for the drugs used.

The full write-up is in our report.

## Files

| File | What it is |
|---|---|
| `Q1_inconsistency_detection_v2.ipynb` | Q1: automatic labels, models A/B/C, evaluation on the annotated reviews |
| `Q2_condition_classification_clustering_v2.ipynb` | Q2: condition classification, K-Means / NMF clustering, side-effect themes |
| `text_mining_project-2.ipynb` | Our first Q1 attempt. Kept for reference only; it used a Hugging Face copy of the data and did not remove duplicates, so its numbers are not the final ones |
| `gold_new_labeled.csv` | 150 annotated test reviews for Q1 (column `human_label`) |
| `gold_extra_labeled.csv` | 99 extra annotated low-rated reviews for Q1 |
| `kappa_to_label.csv` | 100 of the annotated reviews, left blank for a team member to label independently (agreement check) |
| `data/` | The original UCI files (`drugsComTrain_raw.tsv`, `drugsComTest_raw.tsv`) |

Both notebooks load and clean the data the same way, so their numbers can be compared.

## Running the notebooks

We used Python 3.12 and scikit-learn 1.9. Install the packages:

```
pip install pandas numpy scipy scikit-learn vaderSentiment tqdm matplotlib seaborn jupyter
```

Then open either notebook from the repo folder and run all cells. They read the data from `data/`. If the folder is missing, the first cells download it from UCI. The random seed is 42 everywhere.

The Q1 notebook takes a few minutes on a laptop, most of it for VADER and the logistic regressions.

To add the agreement check for Q1: fill the `teammate_label` column in `kappa_to_label.csv` with 0 or 1 (without looking at our labels), save it as `kappa_labeled.csv` in the repo folder and re-run the Q1 notebook. It prints Cohen's kappa in section 9.

## Data

UCI Drug Review Dataset (Drugs.com), UCI id 462, CC BY 4.0:
https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com

F. Gräßer, S. Kallumadi, H. Malberg, S. Zaunseder. Aspect-Based Sentiment Analysis of Drug Reviews Applying Cross-Domain and Cross-Data Learning. Proc. International Conference on Digital Health, 2018.

## Use of AI tools

The 249 annotated labels for Q1 were produced by an LLM following our written annotation rule, and an AI assistant helped draft the report. We also used AI to debug and clean up some of our code and to polish the writing.
