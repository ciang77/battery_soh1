import scipy.io
import csv
import matplotlib.pyplot as plt
import pandas as pd



ihi_df1=pd.read_csv("D:/desktop/gpr/hiss.csv")
capacity_df=pd.read_csv("D:/desktop/gpr/Data.csv")
ihi_df=ihi_df1.iloc[:len(capacity_df)]
capacity_df=capacity_df.iloc[:len(ihi_df)]



from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.impute import SimpleImputer
import pandas as pd
import matplotlib.pyplot as plt



X = ihi_df[['HI1', 'HI2','HI3']].values
y = capacity_df['Capacity'].values

# Ensure the lengths match
min_length = min(len(X), len(y))
X = X[:min_length]
y = y[:min_length]

# Normalize features using StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.5, random_state=None)

# Define the Gaussian Process kernel
kernel = C(1.0, (1e-3, 1e3)) * RBF([1.0]*X_scaled.shape[1], (1e-2, 1e2))

# Create and fit the Gaussian Process Regressor
cgpr_model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42)
cgpr_model.fit(X_train, y_train)

y_pred, sigma = cgpr_model.predict(X_test, return_std=True)

# Evaluate the model (you can use metrics like Mean Absolute Error, R-squared, etc.)
from sklearn.metrics import mean_absolute_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Mean Absolute Error: {mae}')
print(f'R-squared: {r2}')

plt.plot(y_test,label='actual')
plt.plot(y_pred,label='predicted')
plt.title('Actual vs. Predicted Values for test data')
plt.legend()
plt.show()

all_preds = cgpr_model.predict(scaler.transform(X[1:]))

cap=list(capacity_df.loc[:0,'Capacity'].values)
cap.extend(all_preds)
all_preds=cap

combined_df = pd.DataFrame({'Actual Capacity': capacity_df['Capacity'], 'Predicted Capacity': all_preds})

plt.figure(figsize=(10, 6))
plt.plot(combined_df['Actual Capacity'], c='g', label='Actual Capacity')
plt.plot(combined_df['Predicted Capacity'], c='r', label='Predicted Capacity')
plt.xlabel('Actual Capacity')
plt.ylabel('Predicted Capacity')
plt.title('Actual vs. Predicted Capacity (Entire Dataset)')
plt.legend()
plt.show()