# file: randomforest2.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. LOAD DATA
df_train = pd.read_csv("df_train.csv")
df_test = pd.read_csv("df_test.csv")

# Tambahkan total_score di train
df_train["total_score"] = (
    df_train["task_achievement"] +
    df_train["coherence_and_cohesion"] +
    df_train["lexical_resource"] +
    df_train["grammatical_range"]
)

# 2. CEK MISSING VALUE
missing_values = df_train[["task_achievement", "coherence_and_cohesion", "lexical_resource", "grammatical_range", "total_score"]].isna().sum()
print("\nJumlah missing value:")
print(missing_values)

# 3. DROP missing values di train
df_train_clean = df_train.dropna(subset=["task_achievement", "coherence_and_cohesion", "lexical_resource", "grammatical_range", "total_score"])

# 4. SPLIT FITUR & TARGET
X_train = df_train_clean[["task_achievement", "coherence_and_cohesion", "lexical_resource", "grammatical_range"]]
y_train = df_train_clean["total_score"]

# 5. TRAIN MODEL
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. EVALUASI di data training
y_train_pred = model.predict(X_train)

mae = mean_absolute_error(y_train, y_train_pred)
mse = mean_squared_error(y_train, y_train_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_train, y_train_pred)

print("\n===== Evaluation on Validation Set =====")
print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

# 7. SIMPAN MODEL
joblib.dump(model, "random_forest_model2.csv")
print("\nModel disimpan!")