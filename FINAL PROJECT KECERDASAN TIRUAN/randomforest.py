import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import joblib

# ======================
# 1. LOAD DATA
# ======================

df_train = pd.read_csv("df_train.csv")

# Hilangkan spasi dari nama kolom
df_train.columns = df_train.columns.str.strip()

print("Header df_train:", df_train.columns.tolist())

# ======================
# 2. Tambahkan total score sebagai target
# ======================

df_train["total_score"] = (
    df_train["task_achievement"] +
    df_train["coherence_and_cohesion"] +
    df_train["lexical_resource"] +
    df_train["grammatical_range"]
)

# CEK MISSING VALUE & BERSIHKAN
print("\nJumlah missing value sebelum dibersihkan:")
print(df_train.isna().sum())

# Drop semua data yang ada NA
df_train_clean = df_train.dropna(subset=["task_achievement", "coherence_and_cohesion", 
                                         "lexical_resource", "grammatical_range", "total_score"])

print("\nJumlah data setelah bersih:", len(df_train_clean))

# ======================
# 3. FEATURES DAN TARGET
# ======================
features = ["task_achievement", "coherence_and_cohesion", "lexical_resource", "grammatical_range"]

X = df_train_clean[features]
y = df_train_clean["total_score"]

# ======================
# 4. SPLIT DATA (TRAIN - TEST)
# ======================

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nJumlah data training :", len(X_train))
print("Jumlah data testing  :", len(X_test))

# ======================
# 5. TRAIN MODEL
# ======================
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ======================
# 6. EVALUASI MODEL
# ======================

# Evaluasi di training set
y_train_pred = model.predict(X_train)
mae_train = mean_absolute_error(y_train, y_train_pred)
mse_train = mean_squared_error(y_train, y_train_pred)
rmse_train = np.sqrt(mse_train)
r2_train = r2_score(y_train, y_train_pred)

print("\n===== Evaluation on Training Set =====")
print(f"MAE  : {mae_train:.2f}")
print(f"MSE  : {mse_train:.2f}")
print(f"RMSE : {rmse_train:.2f}")
print(f"R²   : {r2_train:.2f}")

# Evaluasi di test set
y_test_pred = model.predict(X_test)
mae_test = mean_absolute_error(y_test, y_test_pred)
mse_test = mean_squared_error(y_test, y_test_pred)
rmse_test = np.sqrt(mse_test)
r2_test = r2_score(y_test, y_test_pred)

print("\n===== Evaluation on Test Set =====")
print(f"MAE  : {mae_test:.2f}")
print(f"MSE  : {mse_test:.2f}")
print(f"RMSE : {rmse_test:.2f}")
print(f"R²   : {r2_test:.2f}")

# ======================
# 7. SIMPAN MODEL
# ======================
joblib.dump(model, "random_forest_model.csv")
print("\nModel disimpan ke random_forest_model.csv!")