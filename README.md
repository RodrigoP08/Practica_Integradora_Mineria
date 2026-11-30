Alia<br>
Cynthia<br>
Rodrigo<br>
Valeria<br>


## Árbol de Decisión – Valeria

Se implementó un modelo de clasificación mediante Árbol de Decisión para predecir si una persona presenta prediabetes o diabetes.

**Implementación:**
- Se transformó la variable objetivo original de tres clases a una clasificación binaria.
- Se entrenó un modelo utilizando `DecisionTreeClassifier`.
- Se utilizó `StratifiedGroupKFold` y `GridSearchCV` para optimizar los hiperparámetros.
- Se evaluó el modelo mediante accuracy, precision, recall, F1-score y ROC-AUC.
- Se comparó su rendimiento con un modelo base.
- Se analizó la importancia de las variables y se visualizó un árbol de decisión simplificado.

**Archivos del algoritmo:**

- `notebooks/03_arbol_decision.ipynb`: contiene el proceso de desarrollo, experimentación, evaluación y visualización del modelo.
- `src/arbol_decision.py`: contiene el código limpio para entrenar, guardar, cargar y generar predicciones con el Árbol de Decisión.
- `models/arbol_decision.joblib`: contiene el modelo entrenado para su utilización posterior.


**Mejores parámetros:**
- Profundidad máxima: 9
- Mínimo de muestras por hoja: 200
- Peso de clases: balanceado

**Resultados de evaluación:**

| Métrica | Resultado |
|---|---:|
| Accuracy | 0.7080 |
| Precision | 0.3242 |
| Recall | 0.7868 |
| F1-score | 0.4592 |
| ROC-AUC | 0.8171 |

**Conclusión:**

El Árbol de Decisión obtuvo un ROC-AUC de 0.8171 y logró identificar el 78.68% de los casos positivos. Aunque su accuracy fue menor que la del modelo base, tuvo un mejor desempeño al identificar personas con prediabetes o diabetes.

Las variables con mayor importancia fueron el estado general de salud, la presión arterial alta, el IMC, la edad y el colesterol alto.

## Regresión Logística – Rodrigo

Se implementó un modelo de Regresión Logística con regularización para predecir si una persona presenta prediabetes o diabetes.

**Implementación:**
- Se transformó la variable objetivo original de tres clases a una clasificación binaria (`Diabetes_bin`: 0 = sin diabetes, 1 = prediabetes o diabetes).
- Se dividieron los datos en 80 % para entrenamiento y 20 % para prueba, de forma estratificada.
- Se normalizaron las variables con `StandardScaler`, ajustado solo con el conjunto de entrenamiento.
- Se compararon tres modelos con `LogisticRegression`: sin regularización, Ridge (L2) y Lasso (L1).
- Se utilizó `StratifiedKFold` (5 particiones) y el log-loss para elegir el hiperparámetro alfa (`C = 1/alfa`) entre 25 valores de 0.01 a 10,000.
- Se evaluó el modelo mediante log-loss, precision, recall, F1-score y ROC-AUC. Como solo el 15.8 % de los registros son positivos, se usó como umbral de decisión la proporción de positivos del entrenamiento en lugar de 0.5.
- Se comparó su rendimiento con un modelo base (sin variables).
- Se analizó la importancia de las variables mediante odds ratios.

**Archivos del algoritmo:**

- `notebooks/Regresion_logistica.ipynb`: contiene el proceso de desarrollo, comparación de modelos, análisis de resultados y un ejemplo de predicción.
- `src/regresion_logistica.py`: contiene el código limpio para buscar el mejor alfa, entrenar el modelo Lasso, evaluarlo y guardarlo.
- `models/regresion_logistica_lasso.joblib`: contiene el modelo entrenado (junto con el escalador, las columnas y el umbral) para su utilización posterior.
- `metrics/regresion_logistica_lasso.json`: contiene las métricas y los coeficientes del modelo final.

**Mejores parámetros:**
- Modelo final: Lasso (L1)
- Alfa: 17.8 (`C` ≈ 0.056)
- Umbral de decisión: 0.1576 (proporción de positivos del entrenamiento)

**Resultados de evaluación:**

| Métrica | Resultado |
|---|---:|
| Log-loss (modelo base: 0.4356) | 0.3457 |
| Precision | 0.3396 |
| Recall | 0.7637 |
| F1-score | 0.4701 |
| ROC-AUC | 0.8172 |

**Conclusión:**

La Regresión Logística obtuvo un ROC-AUC de 0.8182 y logró identificar el 76.20 % de los casos positivos. Su log-loss (0.3457) mejora en cerca de 21 % al del modelo base, por lo que las variables sí aportan información. La precisión es baja (0.34): de cada tres personas señaladas, una tiene realmente la condición, por lo que el modelo sirve para priorizar y no para diagnosticar.

Los modelos sin regularización, Ridge y Lasso obtuvieron prácticamente el mismo resultado: con la cantidad de registros y 21 variables no hay sobreajuste que corregir y Lasso no descartó ninguna variable. Se usó Lasso como modelo final porque iguala el desempeño de los otros dos.

Las variables con mayor importancia fueron el estado general de salud, el IMC, la edad, la presión arterial alta y el colesterol alto.


## Aprendizaje no Supervisado - Cynthia

**Archivos del algoritmo:**

Se implementó K-Means para descubrir perfiles de salud sin usar la variable objetivo. Agrupa personas con características similares y complementa los modelos supervisados mostrando qué perfiles concentran mayor riesgo.

**Implementación:**
Se utilizaron 18 variables, con Z-score en las variables no binarias. Se eligió k = 4 mediante el método del codo, la silueta y la interpretabilidad. El modelo final usó n_init=10 y se comprobó su estabilidad con diferentes semillas.

**Archivos del algoritmo:**

- `notebooks/02_kmeans.ipynb`: experimentación, codo, silueta, estabilidad, perfilado, validación externa y consideraciones éticas.
- `src/kmeans.py`: código limpio para entrenar, guardar y asignar un cluster a personas nuevas (`asignar_cluster`).
- `models/kmeans.joblib`: modelo entrenado (junto con escalador, variables, nombres de perfiles y prevalencia por cluster).
- `data/processed/clusters_kmeans.csv`: cluster asignado a cada registro.
- `reports/metrics/kmeans.json`: métricas del modelo final.
- `reports/figures/02_kmeans/`: gráficas (codo, silueta, diabetes por cluster).

**Parámetros (`params.yaml`, bloque `kmeans`):**
- k = 4, n_init = 10, umbral de variables casi constantes = 0.95, muestra para silueta = 15,000

**Resultados:**

| Métrica | Resultado |
|---|---:|
| Silueta promedio (k = 4) | 0.173 |
| Silueta promedio (k = 2) | 0.258 |
| Inercia (WCSS, k = 4) | 1,521,744 |

| Cluster | Perfil | Tamaño | Prediabetes o diabetes |
|---|---|---:|---:|
| 0 | Saludables y activos | 52.1 % | 7.3 % |
| 1 | Mayores con factores de riesgo | 31.8 % | 22.7 % |
| 2 | Malestar mental | 7.4 % | 25.7 % |
| 3 | Limitación física y cardiovascular | 8.7 % | 33.0 % |

Prevalencia global de prediabetes o diabetes: 15.8 %.


**Conclusión:**
Se identificaron cuatro perfiles de salud interpretables. La proporción de prediabetes/diabetes aumentó de 7.3 % a 33.0 % entre los grupos, mostrando relación con el riesgo. Sin embargo, la separación fue moderada, por lo que los clusters no predicen diabetes, sino que complementan los modelos supervisados.


## K-Nearest Neighbors (KNN) – Alia

Se implementó un modelo de clasificación mediante K-Nearest Neighbors para identificar patrones asociados con la presencia de prediabetes o diabetes.

**Implementación:**
- Se transformó la variable objetivo original de tres clases a una clasificación binaria.
- Se seleccionaron las diez variables con mayor información mutua según el EDA.
- Se utilizó StandardScaler dentro de un Pipeline para estandarizar las variables numéricas y ordinales.
- Se compararon estrategias de entrenamiento balanceado y sin balancear.
- Se evaluaron tres valores de K (5, 15 y 31) mediante una partición de validación estratificada por grupos.
- Se comparó el rendimiento del modelo final con un modelo base.
- Se almacenó el Pipeline completo para su posterior integración en el dashboard.

**Archivos del algoritmo:**

- `notebooks/04_knn.ipynb`: desarrollo, experimentación, justificación y evaluación del modelo.
- `src/knn.py`: código limpio para entrenar, evaluar, guardar, cargar y generar predicciones.
- `models/knn.joblib`: Pipeline entrenado.
- `reports/metrics/knn.json`: métricas y configuración del modelo final.
- `reports/metrics/knn_experiments.csv`: resultados de la experimentación.
- `reports/figures/04_knn/`: visualizaciones del algoritmo.

**Mejores parámetros:**

- Número de vecinos: 31
- Distancia: euclidiana
- Votación: uniforme
- Muestreo: balanceado
- Registros de entrenamiento: 10,000

**Resultados de evaluación:**

| Métrica | Valor |
| --- | --- |
| Accuracy | 0.7046 |
| Balanced accuracy | 0.7329 |
| Precision | 0.3195 |
| Recall | 0.7741 |
| F1-score | 0.4524 |
| ROC-AUC | 0.8053 |

**Conclusión:**

KNN obtuvo un ROC-AUC de 0.8053 e identificó el 77.41 % de los casos positivos. El balanceo de clases permitió mejorar el rendimiento respecto a las configuraciones sin balancear. Sin embargo, la baja precisión y la cantidad de falsos positivos limitan su aplicación. En concordancia con los principios bioéticos del proyecto, el modelo tiene fines académicos y exploratorios, no de diagnóstico médico.
