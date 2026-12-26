# Student Performance Prediction

Predicts a student's final math grade (G3, out of 20) using scikit-learn.

- Data: UCI Student Performance dataset (student-mat.csv)
- Pipeline: preprocessing (fill missing values, scale numbers, one-hot encode text) + model
- Search: GridSearchCV with 5-fold cross-validation, comparing Ridge and Random Forest
- Result on held-out test set: MAE 3.01, RMSE 3.76, R2 0.31 (baseline MAE 3.65)
- Model saved with joblib (student_model.joblib)
- API: FastAPI, POST /predict returns the predicted grade

## Run
pip install -r requirements.txt
python student_performance.py
python -m uvicorn main:app --reload