import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from sklearn.feature_selection import RFE

def load_data(csv_file, label_col='label'):
    df = pd.read_csv(csv_file)
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found")
    X = df.drop(columns=[label_col])
    y = df[label_col]
    return df, X, y

def xgb_rfe_feature_selection(csv_file, label_col='label', n_features_to_select=None,
                              cv_folds=5, output_prefix="xgb_rfe"):
    """
    Perform Recursive Feature Elimination (RFE) with XGBoost to select best features

    Args:
        csv_file: Path to CSV input file with features + label column
        label_col: Name of label column in CSV
        n_features_to_select: Number of features to select via RFE (None = half features)
        cv_folds: Number of CV folds
        output_prefix: Filename prefix for saving output CSVs

    Returns:
        feature_ranking_df: DataFrame of features ranked by importance (lower rank = better)
        selected_features: List of feature names selected by RFE
    """
    df, X, y = load_data(csv_file, label_col)
    feature_names = list(X.columns)
    num_features = X.shape[1]

    if n_features_to_select is None:
        n_features_to_select = num_features // 2  # default to select half features

    # Initialize XGBClassifier as estimator for RFE
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', verbosity=0,
                        random_state=42)

    # Initialize RFE with XGBClassifier
    rfe = RFE(estimator=xgb, n_features_to_select=n_features_to_select, step=1, verbose=0)

    # Fit RFE
    print("Fitting RFE with XGBoost...")
    rfe.fit(X, y)

    # Get feature ranking and support mask
    ranking = rfe.ranking_
    support = rfe.support_

    # Combine feature names with ranking and support
    feature_ranking_df = pd.DataFrame({
        'Feature': feature_names,
        'Rank': ranking,
        'Selected': support
    }).sort_values('Rank')

    feature_ranking_df.to_csv(f"{output_prefix}_feature_ranking.csv", index=False)
    print(f"Feature ranking saved to {output_prefix}_feature_ranking.csv")

    selected_features = feature_ranking_df[feature_ranking_df['Selected']]['Feature'].tolist()

    # Evaluate model performance using selected features with CV
    print(f"Evaluating model performance with top {len(selected_features)} features...")

    X_selected = X[selected_features]

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    scores = cross_val_score(xgb, X_selected, y, cv=cv, scoring='accuracy')

    print(f"Cross-validated accuracy with selected features: {scores.mean():.4f} (+/- {scores.std():.4f})")

    # Save dataset with selected features + label
    df_selected = df[selected_features + [label_col]]
    df_selected.to_csv(f"{output_prefix}_selected_features.csv", index=False)
    print(f"Selected features dataset saved to {output_prefix}_selected_features.csv")

    # Optionally, print and monitor feature selection progress by manual stepwise RFE if needed
    # But sklearn RFE does not directly expose intermediate step scores

    return feature_ranking_df, selected_features

# Example usage:
feature_ranking, selected_feats = xgb_rfe_feature_selection(
    csv_file='FastText_train_CAB.csv',
    label_col='label',
    n_features_to_select=20,
    cv_folds=5,
    output_prefix='xgb_rfe'
)

print("\nFinal selected features:")
for i, f in enumerate(selected_feats, 1):
    print(f"{i}. {f}")
