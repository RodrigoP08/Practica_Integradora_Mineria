"""Dashboard académico BRFSS 2015. Ejecutar desde la raíz del repositorio."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
REPORTS = ROOT / 'reports'
FILES = {'Árbol de decisión':'arbol_decision', 'Regresión logística':'regresion_logistica_lasso', 'KNN':'knn', 'K-Means':'kmeans'}
BINARY = {'HighBP':'Presión arterial alta','HighChol':'Colesterol alto','CholCheck':'Control de colesterol en 5 años','Smoker':'Fumó al menos 100 cigarrillos en su vida','Stroke':'Antecedente de accidente cerebrovascular','HeartDiseaseorAttack':'Enfermedad cardíaca o infarto','PhysActivity':'Actividad física en últimos 30 días','Fruits':'Fruta al menos una vez al día','Veggies':'Verduras al menos una vez al día','HvyAlcoholConsump':'Consumo elevado de alcohol (código BRFSS)','AnyHealthcare':'Cobertura sanitaria','NoDocbcCost':'No pudo consultar por costo','DiffWalk':'Dificultad para caminar'}
AGE = ['18–24','25–29','30–34','35–39','40–44','45–49','50–54','55–59','60–64','65–69','70–74','75–79','80 o más']
EDU = ['Sin escolaridad o solo kínder','Primaria parcial (1–8)','Secundaria parcial (9–11)','High school completo','Universidad parcial (1–3 años)','Universidad 4 años o más']
INC = ['Menos de 10 mil','10–<15 mil','15–<20 mil','20–<25 mil','25–<35 mil','35–<50 mil','50–<75 mil','75 mil o más']
CLASSES = {0:'Clase 0 · Sin diabetes reportada',1:'Clase 1 · Prediabetes o diabetes'}

@st.cache_resource
def load_model(stem, mtime):
    return joblib.load(MODELS / (stem + '.joblib'))

def metric_data(stem):
    p = REPORTS / 'metrics' / (stem + '.json')
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}

def predict_all(models, row):
    results = {}
    for name, m in models.items():
        if name == 'K-Means':
            x = row.astype(float).copy()
            cols = m['cols_escalar']
            x[cols] = m['scaler'].transform(x[cols])
            x = x[m['variables']]
            raw = int(m['modelo'].predict(x)[0])
            cluster = m['mapa_etiquetas'][raw]
            distances = m['modelo'].transform(x)[0]
            results[name] = {'cluster':cluster,'profile':m['nombres_cluster'][cluster], 'prevalence':m['prevalencia_pct'][cluster], 'distances':{str(m['mapa_etiquetas'][i]):float(d) for i,d in enumerate(distances)}}
        elif name == 'Regresión logística':
            x = m['scaler'].transform(row[m['columnas']])
            p = float(m['modelo'].predict_proba(x)[0, list(m['modelo'].classes_).index(1)])
            results[name] = {'class':int(p >= m['umbral']), 'score':p, 'threshold':m['umbral']}
        else:
            x = row[list(m.feature_names_in_)]
            results[name] = {'class':int(m.predict(x)[0]), 'score':float(m.predict_proba(x)[0,list(m.classes_).index(1)])}
    return results

def main():
    st.set_page_config(page_title='BRFSS | Laboratorio de modelos', page_icon='📊', layout='wide')
    st.title('BRFSS 2015 | Laboratorio de modelos')
    st.caption('MINERÍA DE DATOS  /  PRÁCTICA INTEGRADORA  /  DEMOSTRACIÓN ACADÉMICA')
    st.info('Usa exclusivamente perfiles ficticios de adultos. Las salidas reproducen modelos académicos sobre datos autorreportados de EE. UU.; no son diagnósticos ni estimaciones clínicas individuales. No se guardan las entradas desde esta aplicación.')
    models = {}
    for name, stem in FILES.items():
        p = MODELS / (stem + '.joblib')
        if not p.exists():
            st.error(f'Falta {p.relative_to(ROOT)}. Restaura los artefactos con dvc pull o dvc checkout antes de abrir el dashboard.')
        else:
            try: models[name] = load_model(stem, p.stat().st_mtime_ns)
            except Exception as e: st.error(f'No se pudo cargar {name}: {e}')
    if len(models) != 4: st.stop()
    st.success('4 modelos cargados · sin reentrenamiento')
    st.subheader('01 / Perfil ficticio de entrada')
    st.caption('Edita una sola observación; las cuatro salidas se recalculan automáticamente.')
    values = {}
    with st.expander('Características del caso ficticio', expanded=True):
        cols = st.columns(3)
        with cols[0]:
            values['Age'] = st.selectbox('Edad (grupo)', range(1,14), index=7, format_func=lambda x: AGE[x-1])
            values['Sex'] = st.selectbox('Sexo registrado en BRFSS', [0,1], format_func=lambda x: ['Mujer','Hombre'][x])
            values['Education'] = st.selectbox('Escolaridad', range(1,7), index=4, format_func=lambda x: EDU[x-1])
            values['Income'] = st.selectbox('Ingreso anual del hogar (USD)', range(1,9), index=5, format_func=lambda x: INC[x-1])
            values['BMI'] = st.number_input('BMI (valor sintético entero)', min_value=12, max_value=98, value=28, step=1)
            values['GenHlth'] = st.selectbox('Salud general reportada', range(1,6), index=2, format_func=lambda x: ['Excelente','Muy buena','Buena','Regular','Mala'][x-1])
            values['MentHlth'] = st.slider('Días de mala salud mental (últimos 30)',0,30,0)
            values['PhysHlth'] = st.slider('Días de mala salud física (últimos 30)',0,30,0)
        for i,(key,label) in enumerate(BINARY.items()):
            with cols[1+i%2]:
                values[key] = st.radio(label,[0,1],index=int(key in ['CholCheck','PhysActivity','Fruits','Veggies','AnyHealthcare']),format_func=lambda x:'Sí' if x else 'No',horizontal=True,key=key)
    row = pd.DataFrame([values])
    try: results = predict_all(models,row)
    except Exception as e:
        st.exception(e); st.stop()
    st.subheader('02 / Resultados simultáneos')
    cards = st.columns(4)
    for card,(name,r) in zip(cards,results.items()):
        with card:
            st.markdown('**'+name+'**')
            if 'class' in r:
                st.metric('Puntuación de clase 1',f"{r['score']:.1%}")
                st.write(CLASSES[r['class']])
                st.progress(r['score'])
                if 'threshold' in r: st.caption(f"Umbral entrenado: {r['threshold']:.4f}")
            else:
                st.metric('Clúster asignado',str(r['cluster']))
                st.write(r['profile'])
                st.caption(f"Prevalencia histórica del grupo: {r['prevalence']:.1f}% (no individual)")
    st.caption('Las puntuaciones de clasificación no están calibradas para uso clínico. K-Means no es un clasificador de diabetes.')
    st.subheader('03 / Visualizaciones y evaluación')
    left,right = st.columns(2)
    with left:
        st.markdown('**Puntuaciones de los tres clasificadores · caso actual**')
        st.bar_chart(pd.DataFrame({'Clase 1':[r['score'] for r in results.values() if 'score' in r]},index=[n for n,r in results.items() if 'score' in r]))
    with right:
        st.markdown('**K-Means · distancia a cada centroide**')
        st.bar_chart(pd.Series(results['K-Means']['distances'],name='Distancia euclidiana').sort_index())
    metrics = {}
    for name,stem in FILES.items():
        if name == 'K-Means': continue
        m = metric_data(stem); m = m.get('metrics',m)
        metrics[name] = {'Precisión':m.get('precision'), 'Recall':m.get('recall'), 'F1':m.get('f1'), 'AUC':m.get('auc',m.get('roc_auc'))}
    st.markdown('**Métricas históricas guardadas en el repositorio**')
    st.bar_chart(pd.DataFrame(metrics).T)
    st.dataframe(pd.DataFrame(metrics).T, use_container_width=True)
    st.caption('Logística usa una partición estratificada diferente de la división por grupos de árbol y KNN; no es una comparación experimental estrictamente equivalente.')
    a,b = st.columns(2)
    with a:
        st.markdown('**Árbol · importancia de características**')
        m = models['Árbol de decisión']; st.bar_chart(pd.Series(m.feature_importances_,index=m.feature_names_in_,name='Importancia').sort_values(ascending=False).head(10))
        st.markdown('**KNN · matriz de confusión histórica**')
        cm = metric_data('knn').get('confusion_matrix')
        if cm is not None: st.dataframe(pd.DataFrame(cm,index=['Real 0','Real 1'],columns=['Pred. 0','Pred. 1']))
    with b:
        st.markdown('**Logística · coeficientes L1 (variables estandarizadas)**')
        m = models['Regresión logística']; st.bar_chart(pd.Series(m['modelo'].coef_[0],index=m['columnas'],name='Coeficiente'))
        st.markdown('**K-Means · prevalencia histórica por grupo (%)**')
        st.bar_chart(pd.Series(models['K-Means']['prevalencia_pct'],name='Prevalencia %').rename(index=str))
    with st.expander('Gráficas originales del proyecto'):
        for folder in ['02_kmeans','03_arbol_decision','04_knn']:
            st.markdown('**'+folder+'**')
            imgs = sorted((REPORTS/'figures'/folder).glob('*.png'))
            if not imgs: st.caption('No hay imágenes locales para esta carpeta.')
            for p in imgs: st.image(str(p),caption=p.stem.replace('_',' '))
    with st.expander('Ver registro codificado enviado a los modelos'):
        st.dataframe(row.T.rename(columns={0:'Valor'}))

if __name__ == '__main__': main()
