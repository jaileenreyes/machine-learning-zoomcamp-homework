import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
import urllib.request

#get the data set
url = "https://raw.githubusercontent.com/alexeygrigorev/datasets/master/car_fuel_efficiency.csv"

# retrieves the file 
urllib.request.urlretrieve(url, "car_fuel_efficiency.csv")

data = pd.read_csv("car_fuel_efficiency.csv")
print(data.head())

# change data for consistency 
# not necessaru for columns we are using but good in practice
#df.columns= df.columns.str.lower().str.replace(' ', '_')

# we will only use these columns
base = ['engine_displacement', 'horsepower', 'vehicle_weight', 'model_year']
df = data
#eda => long tail? 
print(sns.histplot(df.fuel_efficiency_mpg))
plt.show()
# it seems to display a normal distribution. no long tails which is a good thing 

# which column has missing values?
print(df.isnull().sum())
# the following columns have missing values: horsepower

#What's the median (50% percentile) for variable 'horsepower'?
print(df['horsepower'].median())
print(df['horsepower'].quantile(.5))
# the answer is the same for both : 149

#prepare and split the dataset 
# train = 60%, test = 20% and validation = 20%
n = len(df)
print(n)
train = int(n*.6)
print(train)
validation = int((n-train)*.5)
print(validation)
test = n - train - validation
print(test)
print(n == train+test+validation)
# shuffle the dataset and use seed 42
idx = np.arange(n)
np.random.seed(42)
np.random.shuffle(idx)
# split the dataframes
df_train = df.iloc[idx[:train]]
df_validation = df.iloc[idx[train:train+validation]]
df_test = df.iloc[idx[train+validation :]]


#extra cleaning to make it cleaner to work with or easier?
df_train= df_train.reset_index(drop=True)
df_validation= df_validation.reset_index(drop=True)
df_test= df_test.reset_index(drop=True)

# get your y values because we will need it when training the modl 
y_train = df_train.fuel_efficiency_mpg.values
y_validation = df_validation.fuel_efficiency_mpg.values
y_test = df_test.fuel_efficiency_mpg.values
#remove the y from dataframe so we don't accidentally use it 
del df_train['fuel_efficiency_mpg']
del df_validation['fuel_efficiency_mpg']
del df_test['fuel_efficiency_mpg']
print (len(y_train)) # correct

#q3 
# fill in the missing values with 0 
def prepare_X(df, type):
    df= df.copy()
    df_num = df[base]
    if type == 'mean':
        m = df_num['horsepower'].mean()
        df_num = df_num.fillna(m)
    else:
        df_num = df_num.fillna(0)
    return df_num

#print(df_train_zero.head())
#train the model without regularization
def train_linear_regression (X, y) :
    X = np.array(X)
    ones = np.ones(X.shape[0])
    X = np.column_stack([ones, X])
    XTX = X.T.dot(X)
    XTX_inv = np.linalg.inv(XTX)
    w_full = XTX_inv.dot(X.T).dot(y)
    w0 = w_full[0]
    w = w_full[1:]
    #print("works")
    return w0, w
X = prepare_X(df_train, 'zero')
w0, w = train_linear_regression(X, y_train)
y_prediction = w0 + X.dot(w)
#print("the fuel_efficiency prediction is: ", y_prediction)
sns.histplot(y_prediction, color='red')
#alpha is the variable that controls transparency
sns.histplot(y_train, color='blue', alpha=0.5)
plt.show()
# rmse
def rmse(y, y_pred):
    #the difference =  error
    error = y - y_pred
    sq_error = error ** 2
    mean_sq_error = sq_error.mean()
    rmse = np.sqrt(mean_sq_error)
    return rmse
rmse_zero_train = rmse(y_train, y_prediction)
rmse_zero_train = round(rmse_zero_train, 2)
print("The rmse for training for zero is: ", rmse_zero_train)
#validating the model 
X_validation = prepare_X(df_validation, 'zero')

y_val_pred = w0 + X_validation.dot(w)
rmse_val = rmse(y_validation, y_val_pred)
rmse_val = round(rmse_val, 2)
print ("The rmse for zero for validation: ", rmse_val)
#use training only to compute the mean


# now fill in the issing values with the mean of the horsepower variable
X_train_m = prepare_X(df_train, 'mean')
w0, w = train_linear_regression(X_train_m, y_train)
y_pred_m = w0 + X_train_m.dot(w)

sns.histplot(y_pred_m, color='red')
#alpha is the variable that controls transparency
sns.histplot(y_train, color='blue', alpha=0.5)
plt.show()

rmse_tm = rmse(y_train, y_pred_m)
rmse_tm = round(rmse_tm, 2)
print("training rmse for mean: ", rmse_tm)
X_val_m = prepare_X(df_validation, 'mean')
y_val_pred_m = w0 + X_val_m.dot(w)
rmse_val_m = rmse(y_validation, y_val_pred_m)
rmse_val_m = round(rmse_val_m, 2)
print("the rmse for validation for mean : ", rmse_val_m)

#q4 
# using regularization
def train_linear_regression_reg (X, y, r) :
    ones = np.ones(X.shape[0])
    X = np.column_stack([ones, X])
    XTX = X.T.dot(X)
    # add the regulirization before you take the inverse 
    XTX = XTX + r * np.eye(XTX.shape[0])
    XTX_inv = np.linalg.inv(XTX)
    w_full = XTX_inv.dot(X.T).dot(y)
    w0 = w_full[0]
    w = w_full[1:]
    #print("works")
    return w0, w
# fill in with 0's (missing values)

for r in [0.0, 0.01, 0.1, 1, 5, 10, 100]:
    X_train = prepare_X(df_train, 'zero')
    w0, w = train_linear_regression_reg(X_train, y_train, r=r)
    
    X_validation = prepare_X(df_validation, 'zero')
    y_prediction = w0 + X_validation.dot(w)
    score = rmse(y_validation, y_prediction)
    score = round(score, 2)
    #print ("the score for ", r, ": ", score)
    #print("    the w0 for ", r, " is : ", w0)
    print(r, w0, score)
    #they all had the same rsme so I picked 0.0 since it's the smallest

#q5 
n = len(df)
idx = np.arange(n)
rmse_scores = []
for s in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
    # shuffle the dataset and use random seed
    np.random.seed(s)
    np.random.shuffle(idx)
    # split the dataframes
    df_train = df.iloc[idx[:train]]
    df_validation = df.iloc[idx[train:train+validation]]
    df_test = df.iloc[idx[train+validation :]]

    #prepare 
    X = prepare_X(df_train, 'zero')
    w0, w = train_linear_regression(X, y_train)
    
    #validation
    X_val = prepare_X(df_validation, 'zero')
    y_pred = w0 + X_val.dot(w)
    score = rmse(y_validation, y_pred)
    
    #append rmse score to the rmse array to store 
    rmse_scores.append(score)
print ("the standard deviation of the rmse scores is: ", round(np.std(rmse_scores), 3))
