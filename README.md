# Machine Learning

A project on automatically grading algebra solutions with transformer embeddings, plus machine learning lab work.

## Project: grading algebra solutions

Classifies student-written algebra solutions as **incorrect**, **partially correct** or **correct**. Embeddings from GPT-2, BART, MathBERT and RoBERTa are fed to nine classical classifiers and compared with 10-fold cross-validation on 1,860 solutions.

Best classifier for each embedding (mean accuracy over 10 folds):

| Embedding | Pretrained | Fine-tuned | Fine-tuned + feature selection |
|---|---|---|---|
| **MathBERT** | 62.3% (SVM) | 81.5% (Naive Bayes) | **81.6% (Naive Bayes)** |
| RoBERTa | 59.2% (SVM) | 78.8% (Naive Bayes) | 78.8% (Naive Bayes) |
| BART | 60.8% (SVM) | 60.8% (SVM) | – |
| GPT-2 | 56.2% (Random Forest) | – | – |

Fine-tuning made the big difference for MathBERT and RoBERTa; feature selection added little. A dash means there is no result file in this repository.

This was a team project. See the [paper](algebra-grading/paper.pdf) for the authors, method and full tables, [`notebooks/`](algebra-grading/notebooks) for the code and [`results/`](algebra-grading/results) for the scores. The dataset is not included.

## Labs

| Lab | Topic |
|---|---|
| 01 | [Python exercises](labs/lab-01a-python-exercises.ipynb) · [NumPy basics](labs/lab-01b-numpy-basics.ipynb) |
| 02 | [Data exploration](labs/lab-02-data-exploration.ipynb) |
| 03 | [k-nearest neighbours](labs/lab-03-knn.ipynb) |
| 04 | [Evaluating kNN](labs/lab-04-knn-evaluation.ipynb) |
| 05 | [Linear regression and k-means](labs/lab-05-linear-regression-kmeans.ipynb) |
| 06 | [Decision trees](labs/lab-06-decision-trees.ipynb) |
| 07 | [Random forest tuning](labs/lab-07-random-forest-tuning.ipynb) |
| 09 | [Stacking and LIME](labs/lab-09-stacking-lime.ipynb) |
| 10 | [PCA, feature selection, LIME and SHAP](labs/lab-10-pca-feature-selection-shap.py) |

The notebooks were written for Google Colab, so update the Google Drive paths before running them. Lab 10 is a Colab export: remove its `!pip` line to run it as a script.
