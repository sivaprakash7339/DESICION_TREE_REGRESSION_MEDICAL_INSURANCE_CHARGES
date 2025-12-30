import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from transformers import JetMoeModel

# DATA:
# ============================================
data = pd.read_csv(r"C:\Users\sivan\Desktop\ML_DATASET\DESICION_TREE\DESICION_TREE_PRED\MEDICAL_INSURANCE_DATA.csv")
# print("INFO\n",data.info())
# print("DESCRIBE\n",data.describe())
# print("ISNULL\n",data.isnull().sum())
# print("HEAD\n",data.head())
# print("COLUMNS",data.columns)
# print(data.shape)

# OUTLIERS_CHECKING:
# ===============================================
numerical_columns = data.select_dtypes(include=[np.number])
# print("numerical_columns\n\n\n",numerical_columns)

q1 = numerical_columns.quantile(0.25)
q2 = numerical_columns.quantile(0.75)

IQR = q2 - q1

lower_bound = q1 - 1.5 * IQR
upper_bound = q2 + 1.5 * IQR
# print("lower_bound\n",lower_bound)
# print("upper_bound\n",upper_bound)

mask = numerical_columns[(numerical_columns > lower_bound) & (numerical_columns < upper_bound)]
data = data[mask.all(axis=1)]

# LABEL_ENCODING
# ======================================================
data_columns = data.columns
for  col in data_columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

# DATA_SPLIT:
# ===================================================
x = data.drop(columns=["charges"])
y = data['charges']

# TRAIN_TEST_SPLIT :
# =====================================================
x_train ,x_test,y_train,y_test = train_test_split(x,y,test_size=0.25)

scaler = StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.fit_transform(x_test)


# MODEL :
# =========================================================
model = DecisionTreeRegressor()
param = {"criterion" : ['friedman_mse', 'poisson', 'absolute_error', 'squared_error'],
         "max_depth" : range(1,11),
         "min_samples_split" : range(2,11),
         "max_leaf_nodes" : range(2,11)}

rs = RandomizedSearchCV(estimator=model, param_distributions=param,n_iter = 100, scoring="neg_mean_squared_error", cv=5)
rs.fit(x_train,y_train)

best_model = rs.best_estimator_

# UNDERFITTING &OVERFITTING CHECK:
# ======================================================
training_accuracy =best_model.score(x_train,y_train)
print("TRAINING_ACCURACY",training_accuracy)

testing_accuracy = best_model.score(x_test,y_test)
print("TESTING_ACCURACY",testing_accuracy)

# SAVE_MODEL:
# =======================================================
import joblib

save_path = r"C:\Users\sivan\Desktop\ML_DATASET\DESICION_TREE\DESICION_TREE_PRED\DT_REGRESSION_SAVED_MODEL(MEDICAL_CHARGE_PRED).pkl"

joblib.dump(best_model, save_path)

print("MODEL_HAS_SAVED")