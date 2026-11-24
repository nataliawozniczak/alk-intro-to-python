"""Group 3 (w03) - returning: predicts which customers will come back, with a logistic regression.

Authors: Natalia, Agata, Christina
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from ml_base import Analysis


class ReturnPredictor(Analysis):
    """Predicts if a customer comes back (returned = 1) or not (returned = 0).

    Usage:
        model = ReturnPredictor(customers, features=("orders", "recency_days")).fit()
        model.results_                                   # accuracy, baseline_accuracy, n_train, n_test
        model.probability(orders=5, recency_days=30)     # chance that this customer comes back
        model.confusion()                                # 2x2 table of right and wrong predictions
    """
    required_columns = ["returned"]

    def __init__(self, customers, features=("orders", "recency_days")):
        """Check the data and the features. Nothing is computed yet - call fit() for that.

        customers: the table from load_customers()
        features:  the columns the model learns from (default: orders and recency_days)

        Raises:
            TypeError:  if customers is not a DataFrame (from Analysis)
            ValueError: if "returned" is missing, or a feature is not a column of the table
        """
        super().__init__(customers)          # Analysis checks the table and stores a copy in self.data

        self.features = list(features)       # a tuple -> a list, easier to use later

        if len(self.features) == 0:
            raise ValueError("give at least one feature")

        for feature in self.features:
            if feature not in self.data.columns:
                raise ValueError(f"'{feature}' is not a column of the table")
            if feature == "returned":
                raise ValueError("'returned' is the answer - it can't be a feature too")

        self.model = None                    # the LogisticRegression, created in fit()

    def fit(self):
        """Train a logistic regression on 75% of the customers and test it on the other 25%.

        Stores in self.results_ a dict:
            accuracy           - share of correct predictions on the test customers
            baseline_accuracy  - accuracy of always guessing the most common answer
            n_train, n_test    - number of customers in each part
        Returns self.
        """
        X = self.data[self.features]          # the inputs (a table)
        y = self.data["returned"]             # the answer (0 or 1)

        # 75% to learn from, 25% for the exam
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

        # learn on the TRAINING customers only
        self.model = LogisticRegression(max_iter=1000)
        self.model.fit(X_train, y_train)

        # keep the test part, confusion() needs it later
        self.X_test = X_test
        self.y_test = y_test

        # accuracy of the model on the test customers
        accuracy = self.model.score(X_test, y_test)

        # baseline: always guess the answer that is most common among the TRAINING customers
        most_common = y_train.value_counts().idxmax()
        baseline_accuracy = (y_test == most_common).mean()

        self.results_ = {
            "accuracy": round(float(accuracy), 3),
            "baseline_accuracy": round(float(baseline_accuracy), 3),
            "n_train": len(X_train),
            "n_test": len(X_test),
        }
        return self

    def probability(self, **values):
        """Probability (0-1, 3 decimals) that ONE customer comes back.

        Example: model.probability(orders=5, recency_days=30)

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   if a feature is missing or a value is negative
        """
        self.check_fitted()

        # every feature needs a value, and no value may be negative
        for feature in self.features:
            if feature not in values:
                raise ValueError(f"missing value for '{feature}'")
            if values[feature] < 0:
                raise ValueError(f"'{feature}' can't be negative")

        # ONE customer = a table with ONE row and the SAME columns as in training
        row = {}
        for feature in self.features:
            row[feature] = [values[feature]]
        customer = pd.DataFrame(row)

        # predict_proba gives [P(returned = 0), P(returned = 1)] -> we take the second one
        chance = self.model.predict_proba(customer)[0, 1]
        return round(float(chance), 3)

    def confusion(self):
        """2x2 DataFrame on the test customers: rows = what really happened, columns = what the model said.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()

        predicted = self.model.predict(self.X_test)
        table = confusion_matrix(self.y_test, predicted, labels=[0, 1])

        return pd.DataFrame(table,
                            index=["actual 0", "actual 1"],
                            columns=["predicted 0", "predicted 1"])

    def coefficients(self):
        """Extra: one number per feature. Positive = more of it -> more likely to come back.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        return pd.Series(self.model.coef_[0], index=self.features).round(4)
