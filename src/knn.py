"""Entrenamiento reproducible de KNN; experimentación en 04_knn.ipynb."""
from pathlib import Path
import json
import joblib
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'processed'
MODEL_PATH = ROOT / 'models' / 'knn.joblib'
METRICS_DIR = ROOT / 'reports' / 'metrics'
FIGURES_DIR = ROOT / 'reports' / 'figures' / '04_knn'
FEATURES = ['GenHlth', 'HighBP', 'BMI', 'Age', 'HighChol', 'DiffWalk',
            'PhysHlth', 'Income', 'HeartDiseaseorAttack', 'Education']
NUMERIC = ['BMI', 'PhysHlth', 'GenHlth', 'Age', 'Education', 'Income']


def cargar_datos():
    X_train = pd.read_csv(DATA_DIR / 'X_train.csv')
    X_test = pd.read_csv(DATA_DIR / 'X_test.csv')
    y_train = pd.read_csv(DATA_DIR / 'y_train.csv')['Diabetes_012']
    y_test = pd.read_csv(DATA_DIR / 'y_test.csv')['Diabetes_012']
    for X, y in [(X_train, y_train), (X_test, y_test)]:
        if len(X) != len(y) or X.isna().any().any() or y.isna().any():
            raise ValueError('Datos incompletos o desalineados')
        if not y.isin([0, 1, 2]).all():
            raise ValueError('Etiquetas inesperadas')
    return X_train, X_test, (y_train > 0).astype(int), (y_test > 0).astype(int)


def construir_modelo(k, config):
    preprocessor = ColumnTransformer([('num', StandardScaler(), NUMERIC)],
                                     remainder='passthrough')
    return Pipeline([('scale', preprocessor), ('knn', KNeighborsClassifier(
        n_neighbors=k, metric=config['metric'], weights=config['weights'],
        algorithm='kd_tree', n_jobs=2))])


def seleccionar_muestra(y, mode, size, seed):
    if mode == 'balanced':
        if size % 2:
            raise ValueError('sample_size debe ser par')
        sample = pd.concat([y[y == c].sample(n=size // 2, random_state=seed)
                            for c in [0, 1]])
        return sample.sample(frac=1, random_state=seed).index
    if mode == 'natural':
        return y.sample(n=size, random_state=seed).index
    raise ValueError('Estrategia de muestreo desconocida')


def cargar_modelo(ruta=MODEL_PATH):
    return joblib.load(ruta)


def predecir(modelo, X):
    """Devuelve clases y puntuaciones, no probabilidades clínicas."""
    X = X[list(modelo.feature_names_in_)]
    return modelo.predict(X), modelo.predict_proba(X)[:, 1]


def guardar_figura(fig, nombre):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / nombre, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    with open(ROOT / 'params.yaml', encoding='utf-8') as archivo:
        params = yaml.safe_load(archivo)
    seed = params['semilla']
    config = {'sample_size': 10000, 'n_neighbors': 31,
              'sampling': 'balanced', 'metric': 'euclidean',
              'weights': 'uniform'}
    size, k, mode = config['sample_size'], config['n_neighbors'], config['sampling']
    for directory in [MODEL_PATH.parent, METRICS_DIR, FIGURES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = cargar_datos()
    groups = pd.util.hash_pandas_object(X_train, index=False)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_idx, val_idx = next(splitter.split(X_train, y_train, groups))
    X_train, X_test = X_train[FEATURES], X_test[FEATURES]
    y_fit = y_train.iloc[fit_idx]
    X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

    # Reproducir las configuraciones evaluadas en el notebook.
    results, samples = [], {}
    k_values = sorted(set([5, 15, 31, k]))
    for strategy in ['natural', 'balanced']:
        idx = seleccionar_muestra(y_fit, strategy, size, seed)
        samples[strategy] = y_train.loc[idx].value_counts().sort_index()
        for candidate in k_values:
            model = construir_modelo(candidate, config)
            model.fit(X_train.loc[idx], y_train.loc[idx])
            pred = model.predict(X_val)
            results.append({'mode': strategy, 'k': candidate,
                            'balanced_accuracy': balanced_accuracy_score(y_val, pred),
                            'f1': f1_score(y_val, pred, zero_division=0)})
    results_df = pd.DataFrame(results)
    results_df.to_csv(METRICS_DIR / 'knn_experiments.csv', index=False)
    chosen = results_df[(results_df['mode'] == mode) & (results_df['k'] == k)].iloc[0]
    best = results_df.loc[results_df['balanced_accuracy'].idxmax()]
    if (best['mode'], best['k']) != (mode, k):
        print('Aviso: La configuración fija no coincide con la mejor de esta validación.')
        print(best.to_dict())
    k, mode = int(best['k']), str(best['mode'])
    config.update(n_neighbors=k, sampling=mode)
    chosen = best

    # Entrenar el modelo definitivo con los parámetros seleccionados.
    idx = seleccionar_muestra(y_train, mode, size, seed)
    modelo = construir_modelo(k, config)
    modelo.fit(X_train.loc[idx], y_train.loc[idx])
    pred, score = predecir(modelo, X_test)
    metrics = {'accuracy': accuracy_score(y_test, pred),
               'balanced_accuracy': balanced_accuracy_score(y_test, pred),
               'precision': precision_score(y_test, pred, zero_division=0),
               'recall': recall_score(y_test, pred),
               'f1': f1_score(y_test, pred, zero_division=0),
               'roc_auc': roc_auc_score(y_test, score)}
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    joblib.dump(modelo, MODEL_PATH)
    report = {'algorithm': 'K-Nearest Neighbors', 'seed': int(seed),
              'parameters': dict(config), 'features': FEATURES,
              'training_samples': len(idx), 'test_samples': len(y_test),
              'validation_balanced_accuracy': float(chosen['balanced_accuracy']),
              'metrics': {key: float(value) for key, value in metrics.items()},
              'confusion_matrix': cm.tolist()}
    with open(METRICS_DIR / 'knn.json', 'w', encoding='utf-8') as archivo:
        json.dump(report, archivo, indent=4, ensure_ascii=False)

    ax = y_train.value_counts().sort_index().plot.bar(rot=0)
    ax.set(title='Distribución de clases en entrenamiento', xlabel='Clase', ylabel='Registros')
    guardar_figura(ax.figure, 'distribucion.png')
    ax = pd.DataFrame(samples).plot.bar(rot=0)
    ax.set(title='Comparación de estrategias de muestreo', xlabel='Clase', ylabel='Registros')
    guardar_figura(ax.figure, 'balanceo.png')
    fig, ax = plt.subplots()
    for strategy, subset in results_df.groupby('mode'):
        ax.plot(subset['k'], subset['balanced_accuracy'], marker='o', label=strategy)
    ax.set(title='Rendimiento de KNN según K y balanceo', xlabel='K', ylabel='Balanced accuracy', xticks=k_values)
    ax.legend()
    guardar_figura(fig, 'seleccion_k.png')
    display = ConfusionMatrixDisplay(cm, display_labels=['Clase 0', 'Clase 1']).plot(cmap='Blues', values_format='d')
    display.ax_.set_title('Matriz de confusión - KNN')
    guardar_figura(display.figure_, 'matriz_confusion.png')
    display = RocCurveDisplay.from_predictions(y_test, score, name='KNN')
    display.ax_.plot([0, 1], [0, 1], '--', color='gray', label='Aleatorio')
    display.ax_.legend()
    display.ax_.set_title('Curva ROC - KNN')
    guardar_figura(display.figure_, 'curva_roc.png')
    assert (cargar_modelo().predict(X_test.head(5)) == pred[:5]).all()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
