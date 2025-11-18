import pandas as pd
import shap
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# -------------------- Load CSV ----------------------
file_path = ("DDE_angio_train.csv")  # Replace with your file path
df = pd.read_csv(file_path)

# -------------------- Clean Column Names ----------------------
df.columns = df.columns.str.strip()
df = df.loc[:, df.columns.notnull()]
df = df.loc[:, df.columns != ""]
df = df.loc[:, df.columns != " "]

# -------------------- Drop any known bad columns ----------------------
bad_cols = ['features', 'feature', 'unnamed: 0']
df.drop(columns=[col for col in df.columns if col.lower() in bad_cols], inplace=True, errors='ignore')

# -------------------- Separate Features and Labels ----------------------
X = df.drop(columns=["label"])
y = df["label"]

# Only keep numeric feature columns
X = X.select_dtypes(include=[np.number])

# -------------------- Split Train/Test ----------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------- Train XGBoost Model ----------------------
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

# -------------------- Evaluate ----------------------
y_pred = model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------- SHAP Explainer ----------------------
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)

# -------------------- Compute Mean Absolute SHAP Values ----------------------
mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
top_indices = np.argsort(mean_abs_shap)[-20:][::-1]  # Top 20

# Extract top 20 features
X_test_top20 = X_test.iloc[:, top_indices]
shap_values_top20 = shap_values[:, top_indices]

# -------------------- Plot SHAP Summary (No "sum of others") ----------------------
plt.title("SHAP Summary Plot (Top 20 Features)")
shap.summary_plot(shap_values_top20.values, X_test_top20, feature_names=[X_test.columns[i] for i in top_indices], show=True)
