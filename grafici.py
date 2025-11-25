import pandas as pd
import matplotlib.pyplot as plt
import numpy as np






if __name__== "__main__":
   df=pd.read_csv('restaurant_data.csv', sep=',', header='infer', index_col= None)




#scatter plot revenue- average meal price
   sample_df = df.sample(n=1000)
   plt.scatter(x=sample_df["Revenue"], y=sample_df["Average Meal Price"] , color='teal')


   plt.ticklabel_format(useOffset=False, style='plain', axis='x')
   #Questo comando impedisce l'uso di notazione scientifica sull'asse Y, mostrando i valori reali dei ricavi.
   #Se non lo mettiamo, non mette i valori giusti di revenue nel grafico


   plt.title('Relazione tra revenue e average meal price ')
   plt.xlabel('revenue')
   plt.ylabel('average meal price')
   plt.grid(True)
   plt.show()








   # pie cart cuisine


   cuisine_counts = df['Cuisine'].value_counts()


   (df['Cuisine'].value_counts(normalize=True))  # normalizza restituendo la % rispetto al totale


   cuisine = df['Cuisine'].value_counts(normalize=True)
   cuisine.plot.pie(autopct='%.2f %%', ylabel='', legend=True)
   plt.show()


   # istogramma distribuzione della revenue
   df["Revenue"].hist(color="teal")
   plt.ticklabel_format(useOffset=False, style='plain', axis='x')
   plt.title("Distribuzione della Revenue")
   plt.xlabel("Revenue (€)")
   plt.ylabel("Frequenza")
   plt.show()


   revenuePerCucina = df.groupby("Cuisine")["Revenue"].mean()




   # grafico a barre revenue per tipo di cucina
   revenuePerCucina.plot(kind="bar", color="green")
   plt.title("Revenue media per tipo di cucina")
   plt.xlabel("Tipo di cucina")
   plt.ylabel("Revenue media")
   plt.show()
