import pandas as pd


if __name__ == "__main__":
   df=pd.read_csv('restaurant_data.csv', sep=',', header='infer', index_col= None) #no nrows perchè le prendiamo tutte


   print(df.columns)
   print(df.dtypes)


   print("ci sono dei valori nulli?", df.isnull().values.any())


   print(df.head(5)) #per fare un controllo veloce


   #rinomiano perchè gli spazi danno problemi
   df = df.rename(columns={
       "Avg Review Length": "Avg",
       "Ambience Score": "AS"
   })


   df= df.drop(["Avg", "AS", "Chef Experience Years", "Number of Reviews", "Name"], axis=1)
   print(df.columns)




   df=df.sort_values(by="Revenue", ascending= False)




   #aggiungo una nuova colonna: tasso di occupazione
   for index, row in df.iterrows():
       Occupancy = ((row["Weekend Reservations"] + row["Weekday Reservations"]) / (row["Seating Capacity"] * 7)*100)
       Occupancy = round(Occupancy, 2) #vogliamo come risultato 2 cifre dopo la virgola
       df.loc[index, "Occupancy rate"] = Occupancy




   df=df.drop(["Weekend Reservations", "Weekday Reservations"], axis=1)


   revenueMedia = df["Revenue"].mean()
   revenueMedia= round(revenueMedia,2)
   print("media del profitto: ", revenueMedia)


   revenueMediana= df["Revenue"].median()
   revenueMediana=round(revenueMediana,2)
   print("mediana del profitto: ", revenueMediana)




   revenueDevStandard= df["Revenue"].std()
   revenueDevStandard=round(revenueDevStandard,2)
   print("deviazione standard della revenue:", revenueDevStandard)


   #ristoranti che hanno revenue più basse e più alta
   revenueMin=df["Revenue"].min()
   print("revenue più bassa:", revenueMin)
   revenueMax=df["Revenue"].max()
   print("revenue più alta", revenueMax)




   #amp= average meal price
   #media dell'average meal price in base alla location
   AMPperLocation= df.groupby("Location")["Average Meal Price"].mean()
   AMPperLocation=round(AMPperLocation,2)
   print("media del average meal price in base alla",AMPperLocation)


   # media della revenue in base al tipo di cucina
   revenuePerCucina = df.groupby("Cuisine")["Revenue"].mean()
   revenuePerCucina=round(revenuePerCucina,2)
   print("media della revenue in base al tipo di:", revenuePerCucina)


   # media della revenue in base al budget di marketing utilizzato
   revenuePerMarketingBudget = df.groupby("Marketing Budget")["Revenue"].mean()
   revenuePerMarketingBudget=round(revenuePerMarketingBudget,2)
   print("media della reveue in base al", revenuePerMarketingBudget)


   # mediana delle ratings
   ratingMediana = df["Rating"].median()
   ratingMediana=round(ratingMediana,2)
   print("La mediana delle valutazioni è:", ratingMediana)


   # mediana dell'average meal price
   mealPriceMediana = df["Average Meal Price"].median()
   mealPriceMediana=round(mealPriceMediana,2)
   print("La mediana del prezzo medio dei pasti è:", mealPriceMediana, "€")




   # media del tasso di occupazione in base alla location
   MediaOccupancyPerLocation = df.groupby("Location")["Occupancy rate"].mean()
   MediaOccupancyPerLocation=round(MediaOccupancyPerLocation,2)
   print("media del tasso si occupazione in base alla", MediaOccupancyPerLocation)




   #media della revenue in base alle ratings


   df["Rating raggruppamento"] = pd.cut(df["Rating"],
                               bins=[3.0, 3.5, 4.0, 5.0],
                               labels=["Basso", "Medio", "Alto"])


   MediaRevenuePerRating = df.groupby("Rating raggruppamento", observed=False)["Revenue"].mean()
   MediaRevenuePerRating=round(MediaRevenuePerRating,2)
   print("media della revenue in base alle", MediaRevenuePerRating)


   df=df.drop("Rating raggruppamento", axis=1)


   # eseguo one-hot encoding
   df_encoded = pd.get_dummies(df, columns=["Location", "Cuisine", "Parking Availability"])




   print(df_encoded.columns)


   df_encoded.to_csv("new_restaurant_data.csv", sep=',', index=False)
