"""
Credit Scoring Model
Predicts whether an individual is a good or bad credit risk based on
their financial history, using classification algorithms.
"""

import numpy as np  # for numerical operations and random data generation
import pandas as pd  # for handling data in table (DataFrame) format
from sklearn.model_selection import train_test_split  # splits data into training/testing sets
from sklearn.preprocessing import StandardScaler  # scales features to a common numeric range
from sklearn.linear_model import LogisticRegression  # classification algorithm
from sklearn.tree import DecisionTreeClassifier  # classification algorithm
from sklearn.ensemble import RandomForestClassifier  # classification algorithm (ensemble of trees)
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)  # metrics used to evaluate model performance

RANDOM_STATE = 42  # fixed seed so results are reproducible every time we run this


def load_data(n_samples=2000):
    # seeded random number generator so we get the same "random" data every run
    rng = np.random.default_rng(RANDOM_STATE)

    # generate each financial feature for n_samples people
    age = rng.integers(21, 65, n_samples)
    income = rng.normal(50000, 20000, n_samples).clip(10000, 200000)  # avg 50k, capped to a realistic range
    existing_debt = rng.normal(15000, 10000, n_samples).clip(0, 100000)
    payment_history_score = rng.integers(300, 850, n_samples)  # similar range to a real FICO score
    num_late_payments = rng.poisson(1.5, n_samples)  # count data, so Poisson distribution fits best
    credit_utilization = rng.uniform(0, 1, n_samples)  # % of credit limit used, between 0 and 1
    employment_years = rng.integers(0, 40, n_samples)
    loan_amount = rng.normal(20000, 10000, n_samples).clip(1000, 100000)

    # engineered ratio: how much debt relative to income
    debt_to_income = existing_debt / income

    # combine features into one risk score using weighted contributions
    # higher payment history, lower utilization, lower debt-to-income = higher (better) score
    risk_score = (
        (payment_history_score - 300) / 550 * 0.4
        + (1 - credit_utilization) * 0.25
        - debt_to_income * 0.2
        - num_late_payments * 0.05
        + (employment_years / 40) * 0.1
        + rng.normal(0, 0.1, n_samples)  # small random noise to keep it realistic
    )

    # convert the continuous risk score into a binary label:
    # 1 = good credit (above median), 0 = bad credit (below median)
    target = (risk_score > np.median(risk_score)).astype(int)

    # assemble everything into a single table (DataFrame)
    df = pd.DataFrame({
        "age": age,
        "income": income.round(2),
        "existing_debt": existing_debt.round(2),
        "payment_history_score": payment_history_score,
        "num_late_payments": num_late_payments,
        "credit_utilization": credit_utilization.round(3),
        "employment_years": employment_years,
        "loan_amount": loan_amount.round(2),
        "debt_to_income": debt_to_income.round(3),
        "creditworthy": target,  # this is what we'll train the model to predict
    })
    return df


def engineer_features(df):
    df = df.copy()  # avoid modifying the original DataFrame directly
    df["loan_to_income"] = df["loan_amount"] / df["income"]  # new feature: how big the loan is relative to earnings
    return df


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)  # hard predictions: 0 or 1
    y_proba = model.predict_proba(X_test)[:, 1]  # probability of being class 1 (good credit)

    print(f"\n--- {name} ---")
    print("Precision :", round(precision_score(y_test, y_pred), 3))
    print("Recall    :", round(recall_score(y_test, y_pred), 3))
    print("F1-Score  :", round(f1_score(y_test, y_pred), 3))
    print("ROC-AUC   :", round(roc_auc_score(y_test, y_proba), 3))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


def main():
    df = load_data()
    df = engineer_features(df)

    X = df.drop(columns=["creditworthy"])  # X = all input features (everything except the answer column)
    y = df["creditworthy"]  # y = the answer column we want to predict

    # split into 80% training data, 20% testing data
    # stratify=y keeps the same good/bad credit ratio in both the train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print("Train size:", X_train.shape, "Test size:", X_test.shape)

    # scale features so they're all on a similar numeric range
    # Logistic Regression is sensitive to this; tree-based models are not
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # learn the scaling from training data, then apply it
    X_test_scaled = scaler.transform(X_test)  # apply the SAME scaling to test data (don't re-learn it)

    # Logistic Regression needs scaled data
    log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    log_reg.fit(X_train_scaled, y_train)

    # Tree-based models work fine on unscaled data
    dtree = DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)  # max_depth limits complexity to avoid overfitting
    dtree.fit(X_train, y_train)

    rforest = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE)  # 200 trees, averaged together
    rforest.fit(X_train, y_train)

    evaluate_model("Logistic Regression", log_reg, X_test_scaled, y_test)
    evaluate_model("Decision Tree", dtree, X_test, y_test)
    evaluate_model("Random Forest", rforest, X_test, y_test)

    # check which features the Random Forest relied on most
    importances = pd.Series(rforest.feature_importances_, index=X.columns)
    print("\nFeature importances (Random Forest):")
    print(importances.sort_values(ascending=False))


if __name__ == "__main__":
    main()