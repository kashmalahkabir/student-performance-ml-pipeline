# Student Performance Prediction – Viva Notes

## 1. Project Overview
This project predicts a student's final Mathematics grade (G3), out of 20, using Machine Learning and Scikit-learn.

It uses the UCI Student Performance dataset.

## 2. Dataset
- Dataset: student-mat.csv
- Input: Student academic, personal and social information.
- Target variable: G3 (final Mathematics grade).
- CSV separator: Semicolon (;).

## 3. Features and Target
- X contains the input features.
- y contains the target variable G3.
- G1 and G2 are removed from the input features.
- This allows predictions without using the first and second period grades.

## 4. Train-Test Split
The project uses train_test_split().
- Training data: 80%
- Testing data: 20%
- random_state = 42

The training data is used to train the model, while testing data evaluates its performance on unseen records.

## 5. Data Preprocessing

### Numerical Features
A numerical preprocessing pipeline uses:
- SimpleImputer(strategy="median"): fills missing numerical values with the median.
- StandardScaler(): standardizes numerical features.

### Categorical Features
A categorical preprocessing pipeline uses:
- SimpleImputer(strategy="most_frequent"): fills missing categorical values with the most frequent value.
- OneHotEncoder(handle_unknown="ignore"): converts categorical values into numerical columns and handles unseen categories.

### ColumnTransformer
ColumnTransformer applies the appropriate preprocessing pipeline to numerical and categorical columns.

## 6. Machine Learning Models

### Ridge Regression
Ridge is a linear regression model that uses L2 regularization to reduce overfitting.

Its alpha parameter controls the strength of regularization.

### Random Forest Regressor
Random Forest combines predictions from multiple decision trees to predict a numerical value.

Parameters explored:
- n_estimators: number of trees.
- max_depth: maximum depth of each tree.
- min_samples_leaf: minimum samples required in a leaf.

## 7. Machine Learning Pipeline
The Scikit-learn Pipeline combines:
1. Data preprocessing.
2. Machine Learning model.

This ensures that preprocessing is performed consistently during training and prediction.

## 8. Cross-Validation and Hyperparameter Tuning

GridSearchCV is used to find suitable model parameters.

- cv=5 means five-fold cross-validation.
- Both Ridge and Random Forest are compared.
- The search uses negative root mean squared error as its scoring measure.
- n_jobs=-1 allows parallel processing using available CPU cores.

The best estimator is selected based on cross-validation performance.

## 9. Model Evaluation

The project uses three evaluation metrics:

### MAE (Mean Absolute Error)
Measures the average absolute difference between actual and predicted grades. Lower is better.

### RMSE (Root Mean Squared Error)
Measures prediction error while penalizing larger errors more strongly. Lower is better.

### R-squared (R2)
Measures how much variation in the target variable is explained by the model. Higher is generally better.

A DummyRegressor is also used as a baseline for comparison.

The README reports the following held-out test results:
- MAE: 3.01
- RMSE: 3.76
- R2: 0.31
- Baseline MAE: 3.65

## 10. Model Saving and Loading
The project uses Joblib:
- joblib.dump() saves the trained model.
- joblib.load() loads the saved model.

The model is stored in student_model.joblib.

## 11. FastAPI
FastAPI provides an API for making predictions.

### GET /
Returns a message confirming that the prediction API is running.

### POST /predict
- Accepts student information as JSON.
- Converts the input into a Pandas DataFrame.
- Uses the saved model to predict G3.
- Returns predicted_G3 rounded to two decimal places.

## 12. Important Viva Questions

Q1. What is the objective of this project?
To predict a student's final Mathematics grade using Machine Learning.

Q2. What is the target variable?
G3, the final Mathematics grade.

Q3. Why are G1 and G2 removed?
To predict the final grade without using first and second period grades.

Q4. What is preprocessing?
Preparing raw data for Machine Learning by handling missing values and converting features into suitable numerical formats.

Q5. Why is StandardScaler used?
To standardize numerical features so they have comparable scales.

Q6. What is OneHotEncoder?
It converts categorical values into numerical binary columns.

Q7. What is a Pipeline?
It combines preprocessing and model training into a single workflow.

Q8. What is cross-validation?
A method of evaluating a model using different training and validation splits.

Q9. What is GridSearchCV?
A tool that tests parameter combinations using cross-validation to find suitable hyperparameters.

Q10. Why compare Ridge and Random Forest?
They are different regression approaches, and comparison helps identify the better-performing model.

Q11. What is a baseline model?
A simple reference model used to compare the performance of a machine learning model.

Q12. What is Joblib used for?
Saving and loading the trained machine learning model.

Q13. What is FastAPI?
A Python framework used to build APIs.

Q14. What is the purpose of POST /predict?
It receives student information and returns a predicted final grade.

Q15. What is MAE?
The average absolute difference between actual and predicted values.

Q16. What is RMSE?
The square root of the average squared prediction errors.

Q17. What is R-squared?
A metric that measures how much variation in the target is explained by the model.

EOFls
