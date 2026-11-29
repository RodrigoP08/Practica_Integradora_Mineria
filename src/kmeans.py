"""
Modelo final de K-Means (aprendizaje no supervisado).

Este archivo contiene el código limpio para agrupar a las personas en perfiles
de salud, guardar el modelo, asignar un cluster a datos nuevos y calcular las
métricas. NO predice diabetes: la variable objetivo solo se usa al final, como
validación externa (¿cambia la proporción de diabetes entre clusters?).

El proceso de experimentación (codo, silueta, perfilado, sensibilidad) está en:
    notebooks/02_kmeans.ipynb

Uso (desde cualquier carpeta):
    python src/kmeans.py

Entradas : data/processed/X_kmeans.csv, scaler_kmeans.joblib, diabetes_clean.csv,
           params.yaml
Salidas  : models/kmeans.joblib, data/processed/clusters_kmeans.csv,
           reports/metrics/kmeans.json
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# 1. CONFIGURACIÓN Y RUTAS
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "kmeans.joblib"
CLUSTERS_PATH = DATA_DIR / "clusters_kmeans.csv"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics" / "kmeans.json"
PARAMS_PATH = PROJECT_ROOT / "params.yaml"

# Variables que el escalador de la limpieza estandarizó (Z-score)
COLS_ESCALAR = ["BMI", "MentHlth", "PhysHlth", "GenHlth", "Age", "Education", "Income"]

# Valores por defecto; se pueden cambiar en params.yaml (bloque "kmeans")
PARAMS_POR_DEFECTO = {
    "k": 4,                  # número de clusters (elegido con codo + silueta)
    "n_init": 10,            # inicializaciones; se conserva la de menor inercia
    "umbral_variables": 0.95,  # se excluyen variables con >95 % en un solo valor
    "muestra_silueta": 15000,  # la silueta completa es O(n²): se calcula en muestra
}

# Nombres interpretativos. Los clusters se ordenan de
# mejor a peor salud general (GenHlth), por lo que el número es estable.
NOMBRES_CLUSTER = {
    0: "Saludables y activos",
    1: "Mayores con factores de riesgo",
    2: "Malestar mental",
    3: "Limitación física y cardiovascular",
}


def cargar_params():
    """Lee la semilla y los parámetros de K-Means desde params.yaml."""
    params = {}
    if PARAMS_PATH.exists():
        with open(PARAMS_PATH, "r", encoding="utf-8") as archivo:
            params = yaml.safe_load(archivo) or {}

    semilla = params.get("semilla", 42)
    config = {**PARAMS_POR_DEFECTO, **(params.get("kmeans") or {})}
    return semilla, config


# 2. CARGA Y SELECCIÓN DE VARIABLES
def cargar_datos():
    """Carga los datos normalizados para K-Means (sin variable objetivo)."""
    X = pd.read_csv(DATA_DIR / "X_kmeans.csv")
    y = pd.read_csv(DATA_DIR / "diabetes_clean.csv")["Diabetes_012"]  # solo validación

    if len(X) != len(y):
        raise ValueError("X_kmeans y diabetes_clean tienen distinto número de registros.")
    return X, y


def seleccionar_variables(X, umbral):
    """Excluye variables casi constantes (criterio no supervisado)."""
    dominante = X.apply(lambda s: s.round(6).value_counts(normalize=True).iloc[0])
    excluidas = dominante[dominante > umbral].index.tolist()
    variables = [c for c in X.columns if c not in excluidas]
    return variables, excluidas


# 3. ENTRENAMIENTO
def entrenar_modelo(X, k, n_init, semilla):
    """Entrena K-Means y reordena las etiquetas de mejor a peor GenHlth."""
    modelo = KMeans(n_clusters=k, n_init=n_init, random_state=semilla).fit(X)

    orden = X.groupby(modelo.labels_)["GenHlth"].mean().sort_values().index.tolist()
    mapa = {int(viejo): nuevo for nuevo, viejo in enumerate(orden)}
    etiquetas = pd.Series(modelo.labels_).map(mapa).to_numpy()
    return modelo, mapa, etiquetas


# 4. MÉTRICAS
def calcular_metricas(X, y, modelo, etiquetas, variables, excluidas, config, semilla):
    """Métricas internas (inercia, silueta) y validación externa (diabetes)."""
    muestra = X.sample(config["muestra_silueta"], random_state=semilla)
    silueta = silhouette_score(muestra, modelo.predict(muestra))

    y_bin = (y > 0).astype(int)
    prevalencia = (
        pd.Series(y_bin.to_numpy()).groupby(etiquetas).mean().mul(100).round(1)
    )
    tamanos = pd.Series(etiquetas).value_counts().sort_index()

    return {
        "k": int(config["k"]),
        "n_variables": len(variables),
        "variables_usadas": variables,
        "variables_excluidas": excluidas,
        "inercia": round(float(modelo.inertia_), 1),
        "silueta_muestra": round(float(silueta), 4),
        "tamano_clusters": {int(c): int(n) for c, n in tamanos.items()},
        "prevalencia_prediabetes_diabetes_pct": {int(c): float(p) for c, p in prevalencia.items()},
        "prevalencia_global_pct": round(float(y_bin.mean() * 100), 1),
        "normalizacion": "Z-score en 7 variables no binarias (scaler_kmeans); binarias sin cambios",
    }


# 5. GUARDAR Y CARGAR
def guardar_modelo(modelo, mapa, variables, scaler, prevalencia, config, semilla):
    """Guarda el modelo con todo lo necesario para reutilizarlo en el dashboard."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "modelo": modelo,
            "variables": variables,
            "mapa_etiquetas": mapa,
            "scaler": scaler,
            "cols_escalar": COLS_ESCALAR,
            "nombres_cluster": NOMBRES_CLUSTER,
            "prevalencia_pct": prevalencia,
            "k": int(config["k"]),
            "semilla": semilla,
        },
        MODEL_PATH,
    )
    return MODEL_PATH


def cargar_modelo(ruta=MODEL_PATH):
    """Carga el modelo guardado."""
    return joblib.load(ruta)


# 6. ASIGNAR CLUSTER A PERSONAS NUEVAS
def asignar_cluster(df, paquete=None):
    """Asigna un cluster a personas nuevas.

    df: DataFrame con las 21 variables en sus UNIDADES ORIGINALES (como en
    diabetes_clean.csv, sin la columna Diabetes_012). Se estandarizan las 7
    variables no binarias con el mismo escalador usado en el entrenamiento.

    Devuelve un DataFrame con el número y el nombre del cluster, y la
    prevalencia observada de prediabetes/diabetes en ese cluster (es una
    referencia del grupo, NO la probabilidad individual: para eso están los
    modelos supervisados).
    """
    paquete = paquete or cargar_modelo()

    X = df.copy()
    X[paquete["cols_escalar"]] = paquete["scaler"].transform(X[paquete["cols_escalar"]])
    X = X[paquete["variables"]]

    crudas = paquete["modelo"].predict(X)
    cluster = pd.Series(crudas).map(paquete["mapa_etiquetas"]).to_numpy()

    return pd.DataFrame(
        {
            "cluster": cluster,
            "perfil": [paquete["nombres_cluster"][c] for c in cluster],
            "prevalencia_del_cluster_pct": [paquete["prevalencia_pct"][c] for c in cluster],
        },
        index=df.index,
    )


# 7. ENTRENAMIENTO Y GUARDADO
def entrenar_y_guardar():
    """Ejecuta todo el flujo y guarda modelo, etiquetas y métricas."""
    semilla, config = cargar_params()

    X, y = cargar_datos()
    variables, excluidas = seleccionar_variables(X, config["umbral_variables"])
    Xk = X[variables]

    modelo, mapa, etiquetas = entrenar_modelo(Xk, config["k"], config["n_init"], semilla)
    metricas = calcular_metricas(Xk, y, modelo, etiquetas, variables, excluidas, config, semilla)

    scaler = joblib.load(DATA_DIR / "scaler_kmeans.joblib")
    guardar_modelo(modelo, mapa, variables, scaler, metricas["prevalencia_prediabetes_diabetes_pct"], config, semilla)

    pd.DataFrame({"cluster": etiquetas}).to_csv(CLUSTERS_PATH, index=False)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as archivo:
        json.dump(metricas, archivo, indent=2, ensure_ascii=False)

    return modelo, metricas



# 8. PRUEBA DE CARGA Y ASIGNACIÓN
def probar_modelo():
    """Comprueba que el modelo guardado asigne clusters a personas nuevas."""
    original = pd.read_csv(DATA_DIR / "diabetes_clean.csv").drop(columns="Diabetes_012")
    resultado = asignar_cluster(original.head(5))
    print("Asignación de clusters para 5 registros de ejemplo:")
    print(resultado.to_string())


# 9. EJECUCIÓN PRINCIPAL
if __name__ == "__main__":
    modelo, metricas = entrenar_y_guardar()

    print(f"Modelo guardado en: {MODEL_PATH}")
    print(f"k = {metricas['k']} | variables = {metricas['n_variables']} | "
          f"inercia = {metricas['inercia']:,} | silueta = {metricas['silueta_muestra']}")
    print("Tamaño de clusters:", metricas["tamano_clusters"])
    print("% prediabetes/diabetes por cluster:", metricas["prevalencia_prediabetes_diabetes_pct"],
          f"(global {metricas['prevalencia_global_pct']} %)")
    print()
    probar_modelo()
