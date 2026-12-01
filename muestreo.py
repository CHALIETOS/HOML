import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


df = pd.read_csv("valencia_housing.csv")

# 2. Creación del conjunto de prueba mediante Muestreo Estratificado por Renta
# Creamos categorías de renta para garantizar un reparto representativo
df["renta_cat"] = pd.cut(
    df["renta_media"],
    bins=[0.0, 15000, 25000, 35000, 50000, np.inf],
    labels=[2, 4-7]
)

strat_train_set, strat_test_set = train_test_split(
    df, test_size=0.2, stratify=df["renta_cat"], random_state=42
)

# Eliminamos la columna temporal de categorías de renta
for set_ in (strat_train_set, strat_test_set):
    set_.drop("renta_cat", axis=1, inplace=True)

# 3. Separar los predictores (X) y la variable objetivo (y: precio)
valencia = strat_train_set.drop("precio", axis=1)
valencia_labels = strat_train_set["precio"].copy()

# 4. Definir nombres de columnas numéricas y categóricas
num_attribs = ["longitud", "latitud", "renta_media", "antiguedad", 
               "metros_cuadrados", "habitaciones", "banos"]
cat_attribs = ["distrito"]

# 5. Construir los Pipelines de Preprocesamiento
# Pipeline numérico: Imputación por mediana + Escalado estándar
num_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

# Pipeline categórico: Imputación por moda + Codificación One-Hot
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)

# ColumnTransformer completo
preprocessing = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs),
])

# 6. Unir el Pipeline de preprocesamiento con el Modelo Predictivo
model = make_pipeline(preprocessing, RandomForestRegressor(random_state=42))

# 7. Entrenar el modelo
model.fit(valencia, valencia_labels)

# 8. Realizar predicciones y evaluar el RMSE
predictions = model.predict(valencia)
rmse = mean_squared_error(valencia_labels, predictions, squared=False)

print(f"Éxito al entrenar el modelo.")
print(f"RMSE en el conjunto de entrenamiento: {rmse:,.2f} €")