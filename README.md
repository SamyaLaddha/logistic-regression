# Titanic Survival Prediction — Logistic Regression

A binary classification model using Logistic Regression to predict passenger survival on the Titanic. Achieves **81% accuracy** on the test set using features like passenger class, age, sex, and fare.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Zn7vd_7thZiGsQljnI0yIGJ7eYxrCitW)

---

## Results

| Metric | Did Not Survive | Survived |
|--------|----------------|----------|
| Precision | 83% | 79% |
| Recall | 86% | 74% |
| F1-Score | 84% | 76% |
| **Overall Accuracy** | **81.01%** | |

**Correct predictions: 145 / 179 test samples**

---

## Dataset

**Titanic - Machine Learning from Disaster** (Kaggle Competition)

| Property | Value |
|----------|-------|
| Total Records | 891 |
| Features | 12 (original) → 8 (after preprocessing) |
| Target | Survived (0 = No, 1 = Yes) |
| Survival Rate | 38.38% |
| Source | [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic) |

**Missing values handled:**
- Age - 177 missing → filled with median
- Cabin - 687 missing (~77%) → dropped
- Embarked - 2 missing → filled with mode

---

## Features Used

| Feature | Description | Preprocessing |
|---------|-------------|---------------|
| Pclass | Passenger class (1, 2, 3) | Used as-is |
| Sex | Gender | Encoded (male=1, female=0) |
| Age | Age in years | Median imputation |
| SibSp | Siblings/spouses aboard | Used as-is |
| Parch | Parents/children aboard | Used as-is |
| Fare | Ticket fare | Used as-is |
| Embarked_Q | Embarked at Queenstown | One-hot encoded |
| Embarked_S | Embarked at Southampton | One-hot encoded |

---

## Pipeline

```
Load Dataset (891 rows × 12 cols)
        ↓
Data Exploration (shape, info, statistics)
        ↓
Handle Missing Values (Age → median, Embarked → mode, Cabin → dropped)
        ↓
Feature Engineering (drop irrelevant cols, encode Sex, one-hot Embarked)
        ↓
EDA Visualizations (survival by gender, class, age distribution)
        ↓
Train/Test Split (80/20 → 712 train / 179 test)
        ↓
Feature Scaling (StandardScaler)
        ↓
Logistic Regression (max_iter=1000)
        ↓
Evaluation (accuracy=81%, classification report, confusion matrix)
        ↓
Feature Importance (model coefficients)
        ↓
Sample Predictions (145/179 correct)
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3 |
| ML Library | Scikit-learn |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Environment | Google Colab |

---

## Project Structure

```
logistic-regression/
├── logistic_regression.ipynb   # Main notebook with full pipeline
├── README.md                   # Project documentation
└── .gitignore                  # Excludes sensitive files (e.g., kaggle.json)
```

---

## Getting Started

### 1. Open in Google Colab

Click the badge above.

### 2. Upload Kaggle credentials

Upload your kaggle.json to the Colab file browser - the notebook downloads the Titanic dataset automatically.

### 3. Run all cells

**Runtime → Run all**

---

## Key Observations

- **Sex is the strongest predictor** - females had a significantly higher survival rate
- **Passenger class matters** - 1st class passengers survived at much higher rates than 3rd class
- **Age distribution** - children had slightly higher survival rates
- The model achieves **81% accuracy** which is competitive for this classic benchmark
- Precision is higher for non-survivors (83%) than survivors (79%) - the model is slightly better at predicting deaths

---

## Author

**Samya Laddha** - [GitHub](https://github.com/SamyaLaddha)

---

## Acknowledgements

- [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) on Kaggle
- [Scikit-learn Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
