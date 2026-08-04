# CodeAlpha_CreditScoringModel

## Task 1 — Credit Scoring Model (CodeAlpha Machine Learning Internship)

### Objective
Predict an individual's creditworthiness (good vs bad credit risk) using
financial history data, as part of the CodeAlpha ML internship task list.

### Approach
- Generated a dataset with financial features: income, existing debt,
  payment history score, number of late payments, credit utilization,
  employment years, and loan amount.
- Engineered an additional feature: loan-to-income ratio.
- Split the data into training (80%) and test (20%) sets.
- Scaled features using StandardScaler for algorithms sensitive to feature scale.
- Trained and compared three classification algorithms:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- Evaluated each model using Precision, Recall, F1-Score, ROC-AUC, and a
  confusion matrix.
- Analyzed feature importance using the Random Forest model.

### Results
| Model               | Precision | Recall | F1-Score | ROC-AUC |
|----------------------|-----------|--------|----------|---------|
| Logistic Regression  | 0.822     | 0.830  | 0.826    | 0.893   |
| Decision Tree        | 0.741     | 0.760  | 0.751    | 0.822   |
| Random Forest        | 0.793     | 0.785  | 0.789    | 0.871   |

Logistic Regression performed best on this dataset. Payment history score
was the most influential feature in the Random Forest model.

### How to run
pip install -r requirements.txt
python credit_scoring_model.py

### Tools used
Python, NumPy, Pandas, Scikit-learn