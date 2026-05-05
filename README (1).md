# Wine Quality Classification — Decision Tree & Random Forest

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-scratch%20implementation-orange)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-library-green)](https://scikit-learn.org/)

Three assignments implementing and evaluating Decision Tree and Random Forest classifiers on the [Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) from UCI ML Repository.

---

## 📂 Repository Structure

```
.
├── assignments_solution.ipynb   # Complete solution notebook
└── README.md
```

---

## 📋 Assignments Overview

| # | Task | Implementation |
|---|------|---------------|
| 1 | Decision Tree | NumPy from scratch |
| 2 | Random Forest | NumPy from scratch |
| 3 | Decision Tree + Random Forest | scikit-learn |

---

## 📊 Dataset

- **Source:** [UCI ML Repository – Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)
- **Loaded via:** `sklearn.datasets.load_wine`
- **Samples:** 178 instances, 13 features
- **Classes:** 3 wine types (class_0, class_1, class_2)
- **Split:** 80% train / 20% test (stratified)
- **Evaluation metric:** Weighted F1-Score

---

## 🌳 Assignment 1 — Decision Tree (NumPy)

A CART-style binary decision tree built entirely with NumPy.

**Key design choices:**
- **Split criterion:** Gini impurity
- **Prediction:** Majority vote at leaf nodes
- **Hyper-parameters:** `max_depth=10`, `min_samples_split=2`

**Architecture:**
```
DecisionTreeNumpy
├── _gini(y)              — compute Gini impurity
├── _best_split(X, y)     — exhaustive search over features × thresholds
├── _grow(X, y, depth)    — recursive tree construction
└── _traverse(x, node)    — single-sample inference
```

**Result:**

| Metric | Score |
|--------|-------|
| Weighted F1-Score | **0.9168** |
| Accuracy | 0.92 |

---

## 🌲 Assignment 2 — Random Forest (NumPy)

An ensemble of `DecisionTreeNumpy` trees using bootstrap sampling and random feature subsets.

**Key design choices:**
- `n_estimators=100` trees
- **Bootstrap sampling** — each tree trains on a random sample with replacement
- **Feature subsets** — `max_features='sqrt'` features considered per split
- **Aggregation:** Majority vote across all trees

**Architecture:**
```
RandomForestNumpy
├── fit(X, y)
│   ├── Bootstrap sample → X_boot, y_boot
│   ├── Random feature subset → feat_idx
│   └── Train DecisionTreeNumpy on (X_boot[:, feat_idx], y_boot)
└── predict(X)
    └── Majority vote over all trees
```

**Result:**

| Metric | Score |
|--------|-------|
| Weighted F1-Score | **0.9723** |
| Accuracy | 0.97 |

---

## ⚙️ Assignment 3 — scikit-learn Implementations

Same hyper-parameters used for a fair comparison.

```python
DecisionTreeClassifier(max_depth=10, min_samples_split=2, random_state=42)
RandomForestClassifier(n_estimators=100, max_depth=10, max_features='sqrt', random_state=42)
```

**Results:**

| Model | Weighted F1-Score | Accuracy |
|-------|:-----------------:|:--------:|
| Decision Tree (sklearn) | **0.9450** | 0.94 |
| Random Forest (sklearn) | **1.0000** | 1.00 |

---

## 📈 Final Comparison

| Model | Implementation | Weighted F1-Score |
|-------|:-------------:|:-----------------:|
| Decision Tree | NumPy | 0.9168 |
| Decision Tree | scikit-learn | 0.9450 |
| Random Forest | NumPy | 0.9723 |
| Random Forest | scikit-learn | **1.0000** |

### Key Observations

1. **Random Forest > Decision Tree** — Ensembling via bootstrap + feature randomness consistently reduces variance and improves F1.
2. **sklearn ≥ NumPy scratch** — scikit-learn's optimised C extensions and additional heuristics give a small but consistent edge.
3. **sklearn Random Forest achieves perfect F1 (1.0)** on the Wine dataset — the feature space is highly separable when leveraged by an ensemble.

---

## 🚀 Getting Started

### Requirements

```bash
pip install numpy scikit-learn pandas
```

### Run the Notebook

```bash
jupyter notebook assignments_solution.ipynb
```

Or execute all cells non-interactively:

```bash
jupyter nbconvert --to notebook --execute assignments_solution.ipynb
```

---

## 📖 References

- Cortez, P. et al. (2009). *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems.  
- [UCI ML Repository — Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)  
- [scikit-learn DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)  
- [scikit-learn RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
