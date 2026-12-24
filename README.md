# Telecom Customer Churn Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/latifasaidi/telecom-churn-/blob/main/Telecom_Churn.ipynb)

Finding which telecom customers are likely to leave, understanding what sets them apart, and deciding who to contact first. The notebook is written in French.

This project started from a workshop notebook by Bassem Ben Hamed. I rewrote and extended it: a fixed neural network, cross-validated model comparison, ROC curves from probability scores, and a section on which customers to contact first.

## Dataset

Source: the public "Churn in Telecom's dataset", also available on Kaggle. The data is in `churn.csv`.

Source: the public "Churn in Telecom's dataset", also available on Kaggle. It is included here as `churn.csv`.

3,333 customers, 21 columns. 483 customers left (14.5%), so the classes are imbalanced: a model that always predicts "stays" is right 85.5% of the time without finding a single churner.

The phone number is removed at loading, and each charge column is dropped because it is exactly the matching minutes times a fixed price.

## Main findings

| Customer group | Churn rate |
|---|---|
| Total charge of 75 or more | 74.4% |
| 4 or more customer service calls | 51.7% (vs 11.3%) |
| International plan | 42.4% (vs 11.5%) |

## Method

- 80/20 train/test split, stratified. The test set is used only once, for the final evaluation.
- Six models compared with 5-fold stratified cross-validation: kNN, decision tree, random forest, linear SVM, RBF SVM and a Keras neural network.
- Settings chosen on F1, with `class_weight='balanced'` tested where possible.
- Scaling inside each fold, through scikit-learn pipelines.

## Results on the test set

667 customers, 97 of whom left.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Random Forest** | **0.985** | **1.000** | **0.897** | **0.946** | **0.941** |
| Decision Tree | 0.982 | 0.989 | 0.887 | 0.935 | 0.946 |
| RBF SVM | 0.946 | 0.859 | 0.753 | 0.802 | 0.940 |
| Neural network | 0.903 | 0.621 | 0.845 | 0.716 | 0.923 |
| kNN | 0.928 | 0.945 | 0.536 | 0.684 | 0.903 |
| Linear SVM | 0.745 | 0.336 | 0.773 | 0.469 | 0.836 |
| Simple rule | 0.856 | 0.571 | 0.041 | 0.077 | – |

Contacting the 20% of customers with the highest risk score finds 87 of the 97 churners.

## Run it

Click **Open in Colab** above, then upload `churn.csv` when the notebook asks for it.

## Limitations

- These links are correlations, not proven causes.
- The data has no dates, so it can't show how early the risk appears.
- The test set is small: a few customers more or less change the results by several points.
