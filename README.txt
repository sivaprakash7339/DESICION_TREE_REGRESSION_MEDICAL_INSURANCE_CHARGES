## Decision Tree Regression – Medical Insurance Charge Prediction

This project uses a Decision Tree Regression model to predict the medical insurance charge amount based on individual personal and health details.

### Dataset Columns
- age
- sex
- bmi
- children
- smoker
- region
- charges (target variable)

### Problem Statement
The goal of this project is to predict how much medical insurance charge will be provided to a person using features like age, BMI, smoking status, and family details.

### Approach
- Outliers handled using the IQR method
- Categorical features converted using Label Encoding
- Feature scaling applied using StandardScaler
- DecisionTreeRegressor used for model training
- Hyperparameter tuning done using RandomizedSearchCV
- Model performance checked using training and testing scores
- Final trained model saved using joblib

### Model Inference
The trained model is saved and can be reused.
By giving new input values such as age, BMI, smoker status, etc., the model predicts the expected medical insurance charge.

### Saved Model
DT_REGRESSION_SAVED_MODEL(MEDICAL_CHARGE_PRED).pkl
