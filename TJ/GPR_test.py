import scipy.io
import csv
import matplotlib.pyplot as plt
import pandas as pd

mat_data = scipy.io.loadmat('D:/desktop/gpr/B0005.mat')

data = mat_data['B0005']

file=open("Data.csv",'w',newline='')
writer=csv.writer(file)
writer.writerow(['Cycle No.','Cycle Type','Capacity'])

i=1
for row in data[0][0][0][0]:
    if(row[0]==['discharge']):
        writer.writerow([i,row[0][0],row[-1][-1][-1][-1][0][0]])
        i+=1
file.close()
capacity_df = pd.read_csv("D:/desktop/gpr/Data.csv")

df=pd.read_csv("Data.csv")


vmax=3.75
vmin=3.50
i=1
ihi_df=pd.DataFrame()
# voltage_df=pd.DataFrame()
for row in data[0][0][0][0]:
    if(row[0]==['discharge']):
        voltage1=list(row[3][0][0][0][0])
        time=list(row[3][0][0][5][0])
        maxIndex = voltage1.index(min(voltage1, key=lambda x: abs(x - vmax)))
        minIndex= voltage1.index(min(voltage1, key=lambda x: abs(x - vmin)))
        ihi_df.loc[i,'HI1']=time[minIndex]-time[maxIndex]
        i+=1
# print(voltage_df)
ihi_df

vmax=3.9
target_time=500
i=1
for row in data[0][0][0][0]:
    if(row[0]==['charge']):
        voltage1=list(row[3][0][0][0][0])
        time=list(row[3][0][0][5][0])
        closest_index = min(range(len(time)), key=lambda i: abs(time[i] - target_time) if time[i] - target_time >=0 else target_time)
        ihi_df.loc[i,['HI2','Voltage after 500s']]=[abs(3.75-voltage1[closest_index]),voltage1[closest_index]]
        i+=1
ihi_df

target_time=1000
i=1
# ihi_df=pd.DataFrame()
for row in data[0][0][0][0]:
    if(row[0]==['charge']):
        time=list(row[3][0][0][5][0])
        current=list(row[3][0][0][1][0])
        closest_index = min(range(len(time)), key=lambda i: abs(time[i] - target_time) if time[i] - target_time >=0 else target_time)
        ihi_df.loc[i,['HI3','Current after 1000s']]=[abs(1.5-current[closest_index]),current[closest_index]]
        i+=1
ihi_df

vmin=3.9
vmax=4.2
i=1
for row in data[0][0][0][0]:
    if(row[0]==['charge']):
        voltage1=list(row[3][0][0][0][0])
        time=list(row[3][0][0][5][0])
        minIndex= voltage1.index(min(voltage1, key=lambda x: abs(x - vmin)))
        maxIndex = voltage1.index(min(voltage1, key=lambda x: abs(x - vmax)))
        ihi_df.loc[i,['HI4','Time 3.9','Time 4.2']]=[time[maxIndex]-time[minIndex],time[minIndex],time[maxIndex]]
        i+=1
ihi_df

def min_max_normalize(column):
    min_val = column.min()
    max_val = column.max()
    return 0.5 + 0.5 * (column - min_val) / (max_val - min_val)

ihi_df[['HI1','HI2','HI3','HI4']] = ihi_df[['HI1','HI2','HI3','HI4']].apply(min_max_normalize)
ihi_df1=ihi_df[['HI1','HI2','HI3','HI4']]
ihi_df1

for col in ihi_df1:
    plt.plot(ihi_df.index, ihi_df[col], label=col)
    plt.legend()
    plt.show()

ihi_df

ihi_df=ihi_df.loc[ihi_df['HI1']<0.89]

q1=ihi_df['HI2'].quantile(0.25)
q3=ihi_df['HI2'].quantile(0.75)
iqr=q3-q1
print(iqr)
lower_bound=q1-(1.5 * iqr)
upper_bound=q3+(1.5 * iqr)
print(lower_bound,upper_bound)
ihi_df = ihi_df.loc[(ihi_df['HI2'] > lower_bound) & (ihi_df['HI2'] < upper_bound)]

q1=ihi_df['HI3'].quantile(0.25)
q3=ihi_df['HI3'].quantile(0.75)
iqr=q3-q1
print(iqr)
lower_bound=q1-(1.5 * iqr)
upper_bound=q3+(1.5 * iqr)
print(lower_bound,upper_bound)
ihi_df = ihi_df.loc[(ihi_df['HI3'] > lower_bound) & (ihi_df['HI3'] < upper_bound)]

import numpy as np
for col in ihi_df1:
    plt.plot(ihi_df.index, ihi_df[col], label=col)
    plt.legend()
    plt.show()


ihi_df1.to_excel("D:/desktop/gpr/IHIs.xlsx",index=False)
capacity_df=pd.read_csv("D:/desktop/gpr/Data.csv")
ihi_df=ihi_df.iloc[:len(capacity_df)]
capacity_df=capacity_df.iloc[:len(ihi_df)]

import scipy.stats
import pandas as pd

correlation_coefficients_pearson = {}
p_values_pearson = {}
correlation_coefficients_spearman = {}
p_values_spearman = {}

hi_columns = ['HI1', 'HI2', 'HI3', 'HI4']

for hi_column in hi_columns:
    # Pearson correlation
    corr_coeff_pearson, p_value_pearson = scipy.stats.pearsonr(ihi_df[hi_column], capacity_df['Capacity'])
    correlation_coefficients_pearson[hi_column] = corr_coeff_pearson
    p_values_pearson[hi_column] = p_value_pearson

    # Spearman correlation
    corr_coeff_spearman, p_value_spearman = scipy.stats.spearmanr(ihi_df[hi_column], capacity_df['Capacity'])
    correlation_coefficients_spearman[hi_column] = corr_coeff_spearman
    p_values_spearman[hi_column] = p_value_spearman

correlation_df_pearson = pd.DataFrame({
    'HI Indicator': hi_columns,
    'Pearson Correlation Coefficient': [correlation_coefficients_pearson[hi] for hi in hi_columns],
    'P-Value (Pearson)': [p_values_pearson[hi] for hi in hi_columns]
})

correlation_df_spearman = pd.DataFrame({
    'HI Indicator': hi_columns,
    'Spearman Correlation Coefficient': [correlation_coefficients_spearman[hi] for hi in hi_columns],
    'P-Value (Spearman)': [p_values_spearman[hi] for hi in hi_columns]
})

print("Pearson Correlation Coefficients:")
print(correlation_df_pearson)

print("\nSpearman Correlation Coefficients:")
print(correlation_df_spearman)








from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.impute import SimpleImputer
import pandas as pd
import matplotlib.pyplot as plt


imputer = SimpleImputer(strategy='mean')
ihi_df1_imputed = pd.DataFrame(imputer.fit_transform(ihi_df), columns=ihi_df.columns)
ihi_df1_imputed
# Assuming you have a DataFrame 'df' containing your normalized HIs (HI1, HI2, HI3) and Capacity
# Extract features (X) and target variable (y)
X = ihi_df1_imputed[['HI1', 'HI2','HI3']].values
y = capacity_df['Capacity'].values

# Ensure the lengths match
min_length = min(len(X), len(y))
X = X[:min_length]
y = y[:min_length]

# Normalize features using StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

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

all_preds = cgpr_model.predict(scaler.transform(X[101:]))

cap=list(capacity_df.loc[:100,'Capacity'].values)
cap.extend(all_preds)
all_preds=cap

combined_df = pd.DataFrame({'Actual Capacity': capacity_df['Capacity'], 'Predicted Capacity': all_preds})

plt.figure(figsize=(10, 6))
plt.plot(combined_df['Actual Capacity'], c='blue', label='Actual Capacity')
plt.plot(combined_df['Predicted Capacity'], c='red', alpha=0.3, label='Predicted Capacity')
plt.axvline(100)

plt.xlabel('Actual Capacity')
plt.ylabel('Predicted Capacity')
plt.title('Actual vs. Predicted Capacity (Entire Dataset)')
plt.legend()
plt.grid(True)
plt.show()