from sklearn import preprocessing
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler


from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor


import pandas as pd


if __name__ == "__main__":


 #MINMAXSCALER
 #Dati per 500 istanze con dati scalati con MinMaxScaler
 df = pd.read_csv("df_scaled_MinMax.csv", nrows=500)
 print(df.columns)






 # Divido le features dall' etichetta
 X = df.drop("Revenue", axis=1)
 print(X)


 y = df["Revenue"]
 print(y)
 print(X.shape)
 print(y.shape)


 #divido le feautures e le labels in training e test set:
 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)




 #provo il modello support vector machine su dati scalati con MinMaxScaler
 #faccio delle prove con tutti e tre i kernel


 print("MINMAXSCALER")


 print("Dati scalati con MinMaxScaler per 500 istanze")
 #LINEAR
 model = svm.SVR(kernel='linear')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("MinMax scaler- support vector machine- kernel:linear, 500 istanze")
 print("score:" ,r2_score(y_test, y_pred))








 #RBF
 model = svm.SVR(kernel='rbf')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("MinMax scaler- support vector machine- kernel:rbf, 500 istanze")
 print("score:" ,r2_score(y_test, y_pred))




 #POLY
 model = svm.SVR(kernel='poly')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("MinMax scaler- support vector machine- kernel: poly, 500 istanze")
 print("score:", r2_score(y_test, y_pred))








 #modello Random Forest su dati scalati con MinMaxScaler
 model = RandomForestRegressor(n_estimators=500,
                               random_state=42)








 # n_estimators è il numero di alberi della foresta
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("MinMax scaler- random forest, 500 istanze")
 print("score:", r2_score(y_test, y_pred))






#Dati per 1000 istanze con dati scalati con MinMaxScaler




 df = pd.read_csv("df_scaled_MinMax.csv", nrows=1000)
 print("Dati scalati con MinMaxScaler per 1000 istanze")
# print(df["Revenue"])




 # Divido le features dalle etichette




 X = df.drop("Revenue", axis=1)
 #print(X)




 y = df["Revenue"]
 #print(y)
 #print(X.shape)
 #print(y.shape)




 # divido le feautures e le labels in training e test set:




 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)




 # LINEAR con 1000 istanze
 model = svm.SVR(kernel='linear')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("MinMax scaler- support vector machine- kernel:linear, 1000 istanze")
 print("score:", r2_score(y_test, y_pred))




 #Random forest con 1000 istanze
 model = RandomForestRegressor(n_estimators=1000,
                               random_state=42)




 # n_estimators è il numero di alberi della foresta
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("MinMax scaler- random forest, 1000 istanze")
 print("score:", r2_score(y_test, y_pred))












 # Dati per 1500 istanze con dati scalati con MinMaxScaler




 df = pd.read_csv("df_scaled_MinMax.csv", nrows=1500)
 print("Dati scalati con MinMaxScaler per 1500 istanze")
 # print(df["Revenue"])




 # Divido le features dalle etichette




 X = df.drop("Revenue", axis=1)
 # print(X)




 y = df["Revenue"]
 # print(y)
 # print(X.shape)
 # print(y.shape)




 # divido le feautures e le labels in training e test set:




 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)




 # LINEAR con 1500 istanze
 model = svm.SVR(kernel='linear')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("MinMax scaler- support vector machine- kernel:linear, 1500 istanze")
 print("score:", r2_score(y_test, y_pred))








 # Random Forest con 1500 istanze
 model = RandomForestRegressor(n_estimators=1500,
                               random_state=42)








 # n_estimators è il numero di alberi della foresta
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("MinMax scaler- random forest, 1500 istanze")
 print("score:", r2_score(y_test, y_pred))














 #STANDARDSCALER
 #ora provo i modelli sui dati scalati con StandardScaler
 #Dati con 500 istanze
 df2 = pd.read_csv("df_scaled_std.csv", nrows=500)
 print(df["Revenue"])




 X = df2.drop("Revenue", axis=1)
 #print(X)








 y = df2["Revenue"]
 # print(y)
 # print(X.shape)
 # print(y.shape)








 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)


 print("STANDARDSCALER")
 print("Dati scalati con StandardScaler per 500 istanze")


 #modello support vector machine su dati scalati con StandardScaler
 model = svm.SVR(kernel='linear')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("StandarScaler- support vector machine-kernel: linear, 500 istanze")
 print("score:" ,r2_score(y_test, y_pred))












 #provo un altro kernel








 model = svm.SVR(kernel='rbf')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("StandarsScaler- support vector machine-kernel-rbf, 500 istanze")
 print("score:" ,r2_score(y_test, y_pred))








 # provo un altro kernel ancora
 model = svm.SVR(kernel='poly')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("StandarsScaler- support vector machine-kernel-poly, 500 istanze")
 print("score3:", r2_score(y_test, y_pred))








 #modello Random Forest su dati scalati con StandtardScaler




 #con 500 alberi
 model = RandomForestRegressor(n_estimators=500,
                               random_state=42)








 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("Standard Scaler- random forest, 500 istanze")
 print("score:", r2_score(y_test, y_pred))














 # Dati con 1000 istanze
 df2 = pd.read_csv("df_scaled_std.csv", nrows=1000)
 print(df["Revenue"])




 X = df2.drop("Revenue", axis=1)
 #print(X)




 y = df2["Revenue"]
 #print(y)
 #print(X.shape)
 #print(y.shape)




 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)


 print("Dati scalati con StandardScaler per 1000 istanze")


 #LINEAR con 1000 istanze
 model = svm.SVR(kernel='linear')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("StandarScaler- support vector machine-kernel: linear, 1000 istanze")
 print("score:", r2_score(y_test, y_pred))








 #Random Forest con 1000 alberi
 model = RandomForestRegressor(n_estimators=1000,
                               random_state=42)




 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("Standard Scaler- random forest, 1000 istanze")
 print("score:", r2_score(y_test, y_pred))
















 # Dati con 1500 istanze
 df2 = pd.read_csv("df_scaled_std.csv", nrows=1500)






 X = df2.drop("Revenue", axis=1)
 #print(X)




 y = df2["Revenue"]
 #print(y)
 #print(X.shape)
 #print(y.shape)




 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)


 print("Dati scalati con StandardScaler per 1500 istanze")


 # modello support vector machine su dati scalati con StandardScaler
 model = svm.SVR(kernel='linear')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("StandarScaler- support vector machine-kernel: linear, 1500 istanze")
 print("score:", r2_score(y_test, y_pred))








 # Random Forest con 1500 alberi
 model = RandomForestRegressor(n_estimators=1500,
                               random_state=42)




 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("Standard Scaler- random forest, 1500 istanze")
 print("score:", r2_score(y_test, y_pred))














 #DATI NON SCALATI
 #applico i modelli sui dati non scalati
 #dati con 500 istanze
 df= pd.read_csv("new_restaurant_data.csv", nrows=500)
 print(df["Revenue"])




 X = df.drop("Revenue", axis=1)
 #print(X)








 y = df["Revenue"]
 #print(y)
 #print(X.shape)
 #print(y.shape)








 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)


 print("DATI NON SCALATI")


 print("Dati non scalati, 500 istanze")


 #modello support vector machine su dati non scalati
 model = svm.SVR(kernel='linear')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("dati non scalati- support vector machine-kernel: linear")
 print("score:", r2_score(y_test, y_pred))








 # provo un altro kernel








 model = svm.SVR(kernel='rbf')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("dati non scalati- support vector machine-kernel-rbf")
 print("score:", r2_score(y_test, y_pred))








 # provo un altro kernel ancora
 model = svm.SVR(kernel='poly')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("dati non scalati- support vector machine-kernel-poly")
 print("score:", r2_score(y_test, y_pred))








 #modello RandomForest su dati non scalati




 model = RandomForestRegressor(n_estimators=500,
                               random_state=42)








 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("dati non scalati- random forest, 500 istanze")
 print("score:", r2_score(y_test, y_pred))














 #DATI NON SCALATI
 #dati con 1000 istanze
 df= pd.read_csv( "new_restaurant_data.csv", nrows=1000)
 print(df["Revenue"])


 X = df.drop("Revenue", axis=1)
 #print(X)






 y = df["Revenue"]
 # print(y)
 # print(X.shape)
 # print(y.shape)








 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)






 print("Dati non scalati, 1000 istanze")
 #support vector machine su dati non scalati, 1000 istanze
 model = svm.SVR(kernel='linear')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("dati non scalati- support vector machine-kernel: linear")
 print("score:", r2_score(y_test, y_pred))




 #Random Forest su dati non scalati, 1000 istanze
 model = RandomForestRegressor(n_estimators=1000,
                               random_state=42)




 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("dati non scalati- random forest, 1000 istanze")
 print("score:", r2_score(y_test, y_pred))
















 #DATI NON SCALATI
 #Dati con 1500 istanze
 df= pd.read_csv("new_restaurant_data.csv", nrows=1500)
 print(df["Revenue"])


 X = df.drop("Revenue", axis=1)
 #print(X)






 y = df["Revenue"]
 # print(y)
 # print(X.shape)
 # print(y.shape)








 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)




 print("Dati non scalati, 1500 istanze")


 #support vector machine su dati non scalati, 1000 istanze
 model = svm.SVR(kernel='linear')
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("dati non scalati- support vector machine-kernel: linear")
 print("score:", r2_score(y_test, y_pred))






 #Random Forest su dati non scalati, 1500 istanze
 model = RandomForestRegressor(n_estimators=1500,
                               random_state=42)




 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 print("dati non scalati- random forest, 1500 istanze")
 print("score:", r2_score(y_test, y_pred))


