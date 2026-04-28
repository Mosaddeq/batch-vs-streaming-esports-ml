import json
import joblib
import numpy as np
import pandas as pd


class LogisticExplainer:
    def __init__(self, model_path: str, feature_cols_path: str):
        self.pipeline = joblib.load(model_path)

        with open(feature_cols_path, "r", encoding="utf-8") as f:
            self.feature_cols = json.load(f)

        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.classifier = self.pipeline.named_steps["classifier"]

        self.coefficients = self.classifier.coef_[0]
        self.intercept = float(self.classifier.intercept_[0])

    def explain_row(self, row_dict: dict):
        df = pd.DataFrame([row_dict])[self.feature_cols]

        x_transformed = self.preprocessor.transform(df)

        if hasattr(x_transformed, "toarray"):
            x_transformed = x_transformed.toarray()

        x_transformed = np.asarray(x_transformed)[0]

        contributions = x_transformed * self.coefficients
        logit = self.intercept + contributions.sum()
        probability = 1 / (1 + np.exp(-logit))

        items = []
        for feature, raw_value, coef, contrib in zip(
            self.feature_cols,
            df.iloc[0].values,
            self.coefficients,
            contributions
        ):
            items.append({
                "feature": feature,
                "value": float(raw_value),
                "coefficient": float(coef),
                "contribution": float(contrib)
            })

        positive = sorted(
            [x for x in items if x["contribution"] > 0],
            key=lambda x: x["contribution"],
            reverse=True
        )

        negative = sorted(
            [x for x in items if x["contribution"] < 0],
            key=lambda x: x["contribution"]
        )

        return {
            "logit": float(logit),
            "win_probability": float(probability),
            "positive_factors": positive[:5],
            "negative_factors": negative[:5]
        }