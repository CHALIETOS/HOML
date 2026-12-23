import matplotlib.pyplot as plt 
import numpy as np 
import pandas as pd 
from sklearn.linear_model import LinearRegression 

data_root = "https://raw.githubusercontent.com/CHALIETOS/HOML/main/data/felicidad_mundial_2024.csv"

df = pd.read_csv(data_root, sep=";", decimal=",")
df_sinvene = df[df["GDP per capita"] > 0].copy() # se quita venezuela por falta de dato del PIB "DATO ANOMALO"

X = df [["GDP per capita"]].values
Y = df [["Ladder score"]].values

df.plot(kind='scatter', grid=True, x = "GDP per capita", y = "Ladder score")

plt.axis([0, 10.5 , 0 , 10]) #(xmin, xmax, ymin, ymax)
plt.show()

model = LinearRegression()

model.fit(X, Y)

print("theta_0:", model.intercept_[0])
print("theta_1:", model.coef_[0][0])



