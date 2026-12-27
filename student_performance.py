# Student Performance Prediction (Regression)
Keep student-mat.csv in the same folder as this file.
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

`# Step 1: Load the data (the separator in this file is ";")`
df = pd.read_csv("student-mat.csv", sep=";")

# Step 2: show data
print(df.shape)
print(df.head())
print(df.isna().sum().sum(), "missing values")
print(df["G3"].describe())

# Step 3: Features (X) and target (y)
# G1 and G2 were removed so that predictions can be made at the beginning of the course.
X = df.drop(columns=["G1", "G2", "G3"])
y = df["G3"]

# Step 4: Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Step 5: Preprocessing
numeric = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocess = ColumnTransformer([
    ("num", numeric, make_column_selector(dtype_include=np.number)),
    ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
])

# Step 6: Pipeline
pipe = Pipeline([("preprocess", preprocess), ("model", Ridge())])

# Step 7: Cross-validated hyperparameter search (do models compare)
param_grid = [
    {"model": [Ridge()], "model__alpha": [0.1, 1, 10, 100]},
    {"model": [RandomForestRegressor(random_state=42)],
     "model__n_estimators": [100, 300],
     "model__max_depth": [3, 6, None],
     "model__min_samples_leaf": [1, 5]},
]
search = GridSearchCV(pipe, param_grid, cv=5,
                      scoring="neg_root_mean_squared_error", n_jobs=-1)
search.fit(X_train, y_train)
print("Best:", search.best_params_)
print("CV RMSE:", -search.best_score_)


# Step 8:`# Evaluation on the test set, along with the baseline comparison.`
def report(name, model):
    pred = model.predict(X_test)
    print(f"{name}: MAE={mean_absolute_error(y_test, pred):.2f} "
          f"RMSE={np.sqrt(mean_squared_error(y_test, pred)):.2f} "
          f"R2={r2_score(y_test, pred):.2f}")


report("Baseline", DummyRegressor().fit(X_train, y_train))
report("Best model", search.best_estimator_)

# Step 9: Model save and reload
import joblib
joblib.dump(search.best_estimator_, "student_model.joblib")
loaded = joblib.load("student_model.joblib")
report("Reloaded model", loaded)
