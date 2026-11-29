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