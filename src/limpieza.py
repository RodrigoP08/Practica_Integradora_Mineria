"""Reproduce el preprocesamiento de notebooks/01_limpieza.ipynb."""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/diabetes_012_health_indicators_BRFSS2015.csv'
PROCESSED = ROOT / 'data/processed'
TARGET = 'Diabetes_012'
BINARIAS = ['HighBP', 'HighChol', 'CholCheck', 'Smoker', 'Stroke',
            'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
            'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'DiffWalk', 'Sex']
RANGOS = {'Diabetes_012': (0, 2), 'GenHlth': (1, 5), 'Age': (1, 13),
          'Education': (1, 6), 'Income': (1, 8), 'MentHlth': (0, 30),
          'PhysHlth': (0, 30)}
COLS_ESCALAR = ['BMI', 'MentHlth', 'PhysHlth', 'GenHlth', 'Age', 'Education', 'Income']


def limpiar(df):
    # El EDA no detectó nulos ni códigos inválidos; detenerse si cambian los datos.
    faltantes = df.isna().sum().sum()
    print('Valores faltantes:', faltantes)
    if faltantes:
        raise ValueError('Hay valores faltantes; revisar la limpieza antes de continuar.')
    for col in BINARIAS:
        if not df[col].isin([0, 1]).all():
            raise ValueError(f'Valores inválidos en {col}')
    for col, (minimo, maximo) in RANGOS.items():
        if not df[col].between(minimo, maximo).all():
            raise ValueError(f'Valores fuera de rango en {col}')
    if not (df % 1 == 0).all().all():
        raise ValueError('Existen valores no enteros')

    # Conservar duplicados: pueden corresponder a participantes distintos.
    print('Duplicados conservados:', df.duplicated().sum())
    # Conservar outliers: IQR no demuestra que sean errores de captura.
    for col in ['BMI', 'MentHlth', 'PhysHlth']:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        cantidad = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        print(f'Outliers conservados en {col}: {cantidad}')
    return df.astype(int)


def main():
    with (ROOT / 'params.yaml').open(encoding='utf-8') as archivo:
        params = yaml.safe_load(archivo)
    seed = params['semilla']
    df_clean = limpiar(pd.read_csv(RAW))
    X = df_clean.drop(columns=[TARGET])
    y = df_clean[TARGET]

    # División por grupos para mantener perfiles idénticos en el mismo conjunto.
    grupos = pd.util.hash_pandas_object(X, index=False)
    division = GroupShuffleSplit(n_splits=1, test_size=params['test_size'], random_state=seed)
    train_idx, test_idx = next(division.split(X, y, groups=grupos))
    assert not set(grupos.iloc[train_idx]) & set(grupos.iloc[test_idx])
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    archivos = {
        'diabetes_clean': df_clean, 'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test
    }
    for nombre, datos in archivos.items():
        assert not datos.isna().any().any()
        datos.to_csv(PROCESSED / f'{nombre}.csv', index=False)
        print(nombre, datos.shape)
    X_kmeans = X.copy()
    scaler_kmeans = StandardScaler().fit(X[COLS_ESCALAR])
    X_kmeans[COLS_ESCALAR] = scaler_kmeans.transform(X[COLS_ESCALAR])
    X_kmeans.to_csv(PROCESSED / 'X_kmeans.csv', index=False)
    joblib.dump(scaler_kmeans, PROCESSED / 'scaler_kmeans.joblib')
    print('X_kmeans', X_kmeans.shape)


if __name__ == '__main__':
    main()
