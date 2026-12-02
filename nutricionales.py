import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

print(" Christian Garcia Jimenez Nc = 0068")
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 23: Perfiles nutricionales de alimentos
datos_alimentos = {
    "Alimento_ID": [f"ALM-{i:03d}" for i in range(1, 13)],
    "Calorias_100g": [45, 52, 38, 60, 540, 580, 520, 600, 210, 230, 195, 240],
    "Grasas_g": [0.5, 0.8, 0.3, 1.0, 35.0, 40.0, 32.0, 42.0, 8.0, 10.0, 7.5, 11.0],
    "Grupo_Alimenticio": [
        "Frutas", "Verduras", "Frutas", "Vegetales",
        "Frituras", "Chocolates", "Nueces", "Bollería",
        "Carnes Magras", "Quesos", "Pollo", "Pescado"
    ]
}

df = pd.DataFrame(datos_alimentos)
df.to_csv("datos/perfiles_nutricionales.csv", index=False)
print("--- DATOS ORIGINALES DE ALIMENTOS ---")
print(df.head(6))

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Calorias_100g", "Grasas_g"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de alimentos
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada alimento a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- ALIMENTOS AGRUPADOS POR EL MODELO ---")
print(df[["Alimento_ID", "Calorias_100g", "Grasas_g", "Segmento"]])

# Diccionario de recomendaciones nutricionales por segmento detectado
# Nota: Con random_state=42 y estos datos:
# Grupo 0 = Altas calorías y grasas (ALM-005 a ALM-008)
# Grupo 1 = Bajas calorías y grasas (ALM-001 a ALM-004)
# Grupo 2 = Calorías y grasas moderadas (ALM-009 a ALM-012)
catalogo_recomendaciones = {
    0: "Consumo moderado u ocasional (Alta densidad calórica y grasa)",
    1: "Consumo diario libre (Bajos en calorías y grasas)",
    2: "Incluir en comidas principales como fuente proteica/energética"
}

# Mapeamos la recomendación según el segmento asignado
df["Recomendacion_Nutricional"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN NUTRICIONAL ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Alimento {fila['Alimento_ID']} (Grupo {fila['Segmento']}) -> Recomendar: {fila['Recomendacion_Nutricional']}")

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Grasas_g",
    y="Calorias_100g",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Segmentación de Alimentos por Perfil Nutricional 0068", fontsize=14)
plt.xlabel("Grasas por cada 100g (g) 0068", fontsize=11)
plt.ylabel("Calorías por cada 100g (kcal) 0068", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print(" Christian Garcia Jimenez Nc = 0068")