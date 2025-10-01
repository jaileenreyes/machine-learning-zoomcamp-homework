import numpy as np
import pandas as pd
import os

#Q1 pandas version
print("The pandas version I'm using is:", pd.__version__)

#I was originally using df = pd.read_csv("car_fuel_efficiency.csv") since the two files were in the same folder but this stopped working once I pusehd my code 
df = pd.read_csv(r"c:\Users\Jaileen\Documents\machine-learning-zoomcamp-homework\01-intro\car_fuel_efficiency.csv")
#df = pd.read_csv("car_fuel_efficiency.csv")

#q2 how many record in the dataset
print("The total number of records in the dataframe is:", df.index.stop)
#the answer is 9704 because stop=9704

#q3 how many fuel types are presented in the datatset
print("The number of fuel types is:", df['fuel_type'].nunique())
#fuel_type                 2 so there is two different fuel types

#q4 how many columns in the dataset hae missing values
print(df.isnull().sum())
#the answer if 4 because 4 columns have numbers other than 0

#q5 what's the max fuel efficiency of cars from Asia
df['origin']=df['origin'].str.lower()
dfasia = df.groupby('origin').fuel_efficiency_mpg.max()
print("The max fuel efficiency in cars from Asia is:", dfasia['asia'])
#asia      23.759123

#q6 
#a. find the median value of the horsepower column in the dataset
print("The median horsepower is:", df['horsepower'].median())
# the median is 149.0
#b. next, calculate the most frequent value of the same horsepower column
print("The horsepower mode is:", df['horsepower'].mode())
# the answer is 152.0
#use the fillna method to fill the missing values in the horsepower column 
# with the most frequent value from the previous step.
df['horsepower'] = df['horsepower'].fillna(152.0)
print("After filling in missing values with the median, the new median is:", df['horsepower'].median())
# the new median is 152
#yes, it increased. 

#q7 
#a. select al the cars from asia
cars_from_asia = df[df['origin'] == 'asia']
#print(cars_from_asia)
#b. select only columns 'vehicle_weight' and 'model_year'
cars_from_asia = cars_from_asia[['vehicle_weight', 'model_year']]
#print(cars_from_asia)
#c. select the first 7 values which to me means first seven records
cars_from_asia = cars_from_asia.head(n=7)
#print(cars_from_asia)
#d. get the underlying numpy array and call it x
x = np.array(cars_from_asia)
#e. compute the metrix-matrix multiplication betweent the transpose of x and x
xt= x.T
xtx = xt.dot(x)
#f. invert xtx
xtxinv = np.linalg.inv(xtx)
#g create an array y with values [1100, 1300, 800, 900, 1000, 1100, 1200]
y = np.array([1100, 1300, 800, 900, 1000, 1100, 1200])
#h. Multiply the inverse of XTX with the transpose of X, and then multiply 
# the result by y. Call the result w.
result = xtxinv.dot(xt)
w = result.dot(y)
answer = 0
for i in w:
    answer = answer + i
print("The answer to question 7 is:", answer)