from sklearn import preprocessing
import numpy as np


from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler




import pandas as pd


if __name__ == "__main__":
 df = pd.read_csv('new_restaurant_data.csv', sep=',', header='infer', index_col=None)
 revenue = df["Revenue"]


 df=df.drop("Revenue", axis=1)






 #eseguiamo lo scaling dei dati in 2 modi:


 # MinMaxScaler:




 df_scaled_mm = MinMaxScaler().fit_transform(df)
 df_scaled_mm = pd.DataFrame(df_scaled_mm, columns= [ "Rating", "Seating Capacity", "Average Meal Price",
        "Marketing Budget", "Social Media Followers", "Service Quality Score", "Occupancy rate", "Location_Downtown",
        "Location_Rural", "Location_Suburban", "Cuisine_American", "Cuisine_French",
        " Cuisine_Indian", "Cuisine_Italian", "Cuisine_Japanese", "Cuisine_Mexican",
        "Parking Availability_No", "Parking Availability_Yes"])


 df_scaled_mm["Revenue"] = revenue


 print("dati scalati con MinMaxScaler")
 print(df_scaled_mm.head(5))




 print("Valore massimo rating dopo MinMaxScaling: ", df_scaled_mm["Rating"].max())
 print("Valore minimo rating dopo MinMaxScaling: ", df_scaled_mm["Rating"].min())




 # Salvo il nuovo dataframe in un file csv
 df_scaled_mm.to_csv("df_scaled_MinMax.csv", index=False)


 #StandardScaler


 df_scaled_std = StandardScaler().fit_transform(df)
 df_scaled_std = pd.DataFrame(df_scaled_std, columns=["Rating", "Seating Capacity", "Average Meal Price",
        "Marketing Budget", "Social Media Followers", "Service Quality Score", "Occupancy rate", "Location_Downtown",
        "Location_Rural", "Location_Suburban", "Cuisine_American", "Cuisine_French",
        "Cuisine_Indian", "Cuisine_Italian", "Cuisine_Japanese", "Cuisine_Mexican",
        "Parking Availability_No", "Parking Availability_Yes"])


 df_scaled_std["Revenue"] = revenue


 print("dati scalati con StandardScaler")
 print(df_scaled_std.head(5))




 print("Media di Rating dopo StdScaling: ", df_scaled_std["Rating"].mean()) #si avvicina allo 0
 print("Deviazione standard di Rating dopo StdScaling: ", df_scaled_std["Rating"].std()) # si avvicina ad 1




 # Salvo il nuovo dataframe in un dataset .csv
 df_scaled_std.to_csv("df_scaled_std.csv", index=False)
