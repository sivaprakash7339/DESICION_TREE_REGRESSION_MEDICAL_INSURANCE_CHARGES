import numpy as np
import joblib

save_path = r"C:\Users\sivan\Desktop\ML_DATASET\DESICION_TREE\DESICION_TREE_PRED\DT_REGRESSION_SAVED_MODEL(MEDICAL_CHARGE_PRED).pkl"

model =joblib.load(save_path)

# INPUT :
# =====================================================================
user_input = input ("ENTER==> age,sex,bmi,children,smoker,region\n ")
user_input =np.array(list(map(float, user_input.split(","))))

# 1_DIA_TO_2DIA:
# =======================================================================
user_data=user_input.reshape(1,-1)

# PREDICTION:
# ========================================================================
out = model.predict(user_data)

print(f"YOU_NEED_PAY_   {out[0]} rs")