import pandas as pd
import numpy as np
import seaborn as sns

df = pd.read_csv('car_fuel_efficiency.csv') 
n = len(df)
validation = int(n*.2) 
test = int(n*.2) 
train = n - validation - test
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
def rmse(y, y_pred):
    #the difference =  error
    error = y - y_pred
    sq_error = error ** 2
    mean_sq_error = sq_error.mean()
    rmse = np.sqrt(mean_sq_error)
    return rmse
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
def prepare_X(df, type):
    df= df.copy()
    df_num = df[base]
    if type == 'mean':
        m = df_num['horsepower'].mean()
        df_num = df_num.fillna(m)
    else:
        df_num = df_num.fillna(0)
    return df_num
base = ['engine_displacement', 'horsepower', 'vehicle_weight', 'model_year']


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
    y_train = df_train.fuel_efficiency_mpg.values
    y_validation = df_validation.fuel_efficiency_mpg.values
    y_test = df_test.fuel_efficiency_mpg.values
    del df_train['fuel_efficiency_mpg']
    del df_validation['fuel_efficiency_mpg']
    del df_test['fuel_efficiency_mpg']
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

