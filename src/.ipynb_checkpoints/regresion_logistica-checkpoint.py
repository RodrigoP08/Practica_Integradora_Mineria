"""Regresión logística con Lasso (L1) para predecir prediabetes/diabetes.

Uso (desde cualquier carpeta):
    python src/regresion_logistica.py

Entradas : data/processed/diabetes_clean.csv, params.yaml
Salidas  : metrics/regresion_logistica_lasso.json, models/regresion_logistica_lasso.joblib
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")  # avisos de versiones de scikit-learn

# Rutas calculadas desde la ubicación del archivo: funciona desde cualquier carpeta
RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "processed" / "diabetes_clean.csv"
PARAMS = RAIZ / "params.yaml"
METRICAS = RAIZ / "reports" / "metrics" / "regresion_logistica_lasso.json"
MODELO = RAIZ / "models" / "regresion_logistica_lasso.joblib"


def cargar_params():
    if PARAMS.exists():
        with open(PARAMS) as f:
            p = yaml.safe_load(f)
        return p.get("semilla", 42), p.get("test_size", 0.2)
    return 42, 0.2


def main():
    seed, test_size = cargar_params()

    #  Datos
    df = pd.read_csv(DATOS)
    df["Diabetes_bin"] = (df["Diabetes_012"] > 0).astype(int)  # 1 = prediabetes o diabetes
    X = df.drop(columns=["Diabetes_012", "Diabetes_bin"])
    y = df["Diabetes_bin"]

    #  División y normalización (el escalador se ajusta solo con entrenamiento)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    #  Búsqueda del mejor alfa para Lasso (C = 1/alfa) con validación cruzada y log-loss
    alfas = np.logspace(-2, 4, 25)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    evaluaciones = {}
    for alfa in alfas:
        m = LogisticRegression(penalty="l1", solver="liblinear", C=1 / alfa, max_iter=10_000)
        evaluaciones[alfa] = -cross_val_score(m, X_train_s, y_train, cv=cv, scoring="neg_log_loss", n_jobs=-1).mean()
    mejor_alfa = min(evaluaciones, key=evaluaciones.get)

    # Modelo final
    lasso = LogisticRegression(penalty="l1", solver="liblinear", C=1 / mejor_alfa, max_iter=10_000)
    lasso.fit(X_train_s, y_train)

    # Evaluación en prueba (umbral = proporción de positivos del entrenamiento)
    umbral = y_train.mean()
    p = lasso.predict_proba(X_test_s)[:, 1]
    pred = (p >= umbral).astype(int)
    resultado = {
        "mejor_alfa": round(float(mejor_alfa), 4),
        "umbral": round(float(umbral), 4),
        "log_loss_test": round(float(log_loss(y_test, p)), 5),
        "log_loss_referencia": round(float(log_loss(y_test, np.full(len(y_test), umbral))), 5),
        "auc": round(float(roc_auc_score(y_test, p)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "coef_en_0": int((lasso.coef_ == 0).sum()),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "coeficientes": {c: round(float(v), 4) for c, v in zip(X.columns, lasso.coef_[0])},
    }

    # Guardar salidas
    METRICAS.parent.mkdir(exist_ok=True)
    MODELO.parent.mkdir(exist_ok=True)
    with open(METRICAS, "w") as f:
        json.dump(resultado, f, indent=2)
    joblib.dump({"scaler": scaler, "modelo": lasso, "columnas": list(X.columns),
                 "umbral": float(umbral)}, MODELO)

    print(f"Mejor alfa (Lasso): {mejor_alfa:.3g}")
    print(f"Log-loss prueba: {resultado['log_loss_test']} (referencia {resultado['log_loss_referencia']})")
    print(f"AUC: {resultado['auc']} | Precisión: {resultado['precision']} | "
          f"Recall: {resultado['recall']} | F1: {resultado['f1']}")
    print(f"Coeficientes en 0: {resultado['coef_en_0']} de {lasso.coef_.size}")


if __name__ == "__main__":
    main()