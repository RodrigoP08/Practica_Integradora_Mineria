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

    # Escalamiento supervisado: ajustar exclusivamente con entrenamiento.
    scaler = StandardScaler()
    X_train_scaled = X_train.astype(float)
    X_test_scaled = X_test.astype(float)
    X_train_scaled[COLS_ESCALAR] = scaler.fit_transform(X_train[COLS_ESCALAR])
    X_test_scaled[COLS_ESCALAR] = scaler.transform(X_test[COLS_ESCALAR])

    # K-Means exploratorio: conjunto completo sin etiquetas.
    scaler_kmeans = StandardScaler()
    X_kmeans = X.astype(float)
    X_kmeans[COLS_ESCALAR] = scaler_kmeans.fit_transform(X[COLS_ESCALAR])

    # Variante balanceada de tres clases, tal como se generó en el notebook.
    entrenamiento = X_train_scaled.copy()
    entrenamiento[TARGET] = y_train
    n_min = y_train.value_counts().min()
    balanceado = pd.concat([
        grupo.sample(n=n_min, random_state=seed)
        for _, grupo in entrenamiento.groupby(TARGET)
    ]).sample(frac=1, random_state=seed)
    X_train_bal = balanceado.drop(columns=[TARGET])
    y_train_bal = balanceado[TARGET]

    PROCESSED.mkdir(parents=True, exist_ok=True)
    archivos = {
        'diabetes_clean': df_clean, 'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
        'X_train_bal': X_train_bal, 'y_train_bal': y_train_bal, 'X_kmeans': X_kmeans
    }
    for nombre, datos in archivos.items():
        assert not datos.isna().any().any()
        datos.to_csv(PROCESSED / f'{nombre}.csv', index=False)
        print(nombre, datos.shape)
    joblib.dump(scaler, PROCESSED / 'scaler.joblib')
    joblib.dump(scaler_kmeans, PROCESSED / 'scaler_kmeans.joblib')


if __name__ == '__main__':
    main()
