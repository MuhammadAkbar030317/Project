""" 
Eng yaxshi model bu Linear regression chiqdi filter method bilan feature engineering qilganda
"""

import pandas as pd
df=pd.read_csv("C:/Users/User/Desktop/Projects/Data/engineered_data/filterd_data/engineered_data.csv")

x=df.drop("Sales_Volume", axis=1)
y=df["Sales_Volume"]

from sklearn.model_selection import train_test_split
x_train, x_test,y_train, y_test=train_test_split(x,y,test_size=0.2, random_state=42)

from sklearn.linear_model import LinearRegression
model=LinearRegression()

model.fit(x_train, y_train)
y_pred=model.predict(x_test)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

r2=r2_score(y_pred,y_test)
mae=mean_absolute_error(y_pred,y_test)
mse=mean_squared_error(y_pred,y_test)
rmse=root_mean_squared_error(y_pred,y_test)

print(r2)
print(mae)
print(mse)
print(rmse)