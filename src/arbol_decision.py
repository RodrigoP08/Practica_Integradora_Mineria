
"""
Modelo final de Árbol de Decisión.

Este archivo contiene el código necesario para cargar los datos procesados,
entrenar el modelo definitivo, generar predicciones y guardar o cargar
el modelo para su uso posterior en el dashboard.

El proceso de experimentación y evaluación detallada se encuentra en:
notebooks/03_arbol_decision.ipynb
"""

from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.tree import DecisionTreeClassifier


# ============================================================
# 1. CONFIGURACIÓN Y RUTAS
# ============================================================

# Obtenemos la carpeta principal del proyecto.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Definimos las rutas de los datos, del modelo y de los parámetros.
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "arbol_decision.joblib"
PARAMS_PATH = PROJECT_ROOT / "params.yaml"


# Cargamos la semilla desde params.yaml.
if PARAMS_PATH.exists():
    with open(PARAMS_PATH, "r", encoding="utf-8") as archivo:
        params = yaml.safe_load(archivo) or {}

    SEED = params.get("semilla", 42)
else:
    SEED = 42


# Mejores parámetros obtenidos mediante GridSearchCV.
PARAMETROS_MODELO = {
    "max_depth": 9,
    "min_samples_leaf": 200,
    "class_weight": "balanced",
    "random_state": SEED
}


# ============================================================
# 2. CARGA DE DATOS
# ============================================================

def cargar_datos():
    """Carga los conjuntos de entrenamiento y prueba."""

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_train_original = pd.read_csv(
        DATA_DIR / "y_train.csv"
    )["Diabetes_012"]

    y_test_original = pd.read_csv(
        DATA_DIR / "y_test.csv"
    )["Diabetes_012"]

    # Verificamos que las características y etiquetas estén alineadas.
    if len(X_train) != len(y_train_original):
        raise ValueError(
            "X_train y y_train tienen diferente número de registros."
        )

    if len(X_test) != len(y_test_original):
        raise ValueError(
            "X_test y y_test tienen diferente número de registros."
        )

    # Comprobamos que ambos conjuntos tengan las mismas columnas.
    if X_train.columns.tolist() != X_test.columns.tolist():
        raise ValueError(
            "Las columnas de X_train y X_test no coinciden."
        )

    return X_train, X_test, y_train_original, y_test_original


# ============================================================
# 3. PREPARACIÓN DE LA VARIABLE OBJETIVO
# ============================================================

def preparar_objetivo(y_original):
    """
    Convierte Diabetes_012 de tres clases a clasificación binaria.

    0 = Sin diabetes
    1 = Prediabetes o diabetes
    """

    return (y_original > 0).astype(int)


# ============================================================
# 4. ENTRENAMIENTO DEL MODELO
# ============================================================

def entrenar_modelo(X_train, y_train):
    """Entrena el árbol con los mejores parámetros seleccionados."""

    modelo = DecisionTreeClassifier(**PARAMETROS_MODELO)

    modelo.fit(X_train, y_train)

    return modelo


# ============================================================
# 5. GUARDAR Y CARGAR EL MODELO
# ============================================================

def guardar_modelo(modelo, ruta=MODEL_PATH):
    """Guarda el modelo entrenado en formato joblib."""

    ruta = Path(ruta)

    # Creamos la carpeta si todavía no existe.
    ruta.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(modelo, ruta)

    return ruta


def cargar_modelo(ruta=MODEL_PATH):
    """Carga un modelo previamente entrenado y guardado."""

    ruta = Path(ruta)

    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {ruta}. "
            "Primero ejecuta el entrenamiento."
        )

    return joblib.load(ruta)


# ============================================================
# 6. GENERACIÓN DE PREDICCIONES
# ============================================================

def predecir(modelo, X):
    """
    Genera predicciones y probabilidades.

    0 = Sin diabetes
    1 = Prediabetes o diabetes
    """

    predicciones = modelo.predict(X)

    probabilidades = modelo.predict_proba(X)[:, 1]

    return predicciones, probabilidades


# ============================================================
# 7. ENTRENAMIENTO Y GUARDADO
# ============================================================

def entrenar_y_guardar():
    """Carga los datos, entrena el modelo y guarda el resultado."""

    X_train, _, y_train_original, _ = cargar_datos()

    # Convertimos la variable objetivo a clasificación binaria.
    y_train = preparar_objetivo(y_train_original)

    # Entrenamos el modelo definitivo.
    modelo = entrenar_modelo(X_train, y_train)

    # Guardamos el modelo entrenado.
    ruta_guardado = guardar_modelo(modelo)

    return modelo, ruta_guardado


# ============================================================
# 8. PRUEBA DE CARGA Y PREDICCIÓN
# ============================================================

def probar_modelo():
    """Comprueba que el modelo guardado pueda generar predicciones."""

    # Cargamos el modelo guardado.
    modelo = cargar_modelo()

    # Cargamos los datos de prueba.
    _, X_test, _, _ = cargar_datos()

    # Conservamos el orden de las variables del entrenamiento.
    X_test = X_test[list(modelo.feature_names_in_)]

    # Generamos predicciones y probabilidades.
    predicciones, probabilidades = predecir(modelo, X_test)

    print("Modelo cargado correctamente.")

    print("Primeras 10 predicciones:")
    print(predicciones[:10])

    print("Primeras 10 probabilidades:")
    print(probabilidades[:10])


# ============================================================
# 9. EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":

    # Entrenamos y guardamos el modelo definitivo.
    modelo, ruta = entrenar_y_guardar()

    print(
        f"Modelo de Árbol de Decisión entrenado y guardado en: {ruta}"
    )

    # Comprobamos que el modelo pueda cargarse y utilizarse.
    probar_modelo()
