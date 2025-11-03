# Tarea: Clasificación — Notebook guía

Este README explica paso a paso cómo resolver la tarea de clasificación indicada en el notebook. Incluye instrucciones claras y fragmentos de código (Python, pandas, scikit-learn) para responder cada pregunta. Asegúrate de ejecutar las celdas en el orden indicado y de fijar las semillas (seed) para reproducibilidad.

## Dataset
Archivo CSV disponible aquí:
- GitHub: https://github.com/bigdatadatafan/datasets-clase/blob/main/course_lead_scoring.csv
- Raw CSV (para `pd.read_csv`):  
  `https://raw.githubusercontent.com/bigdatadatafan/datasets-clase/main/course_lead_scoring.csv`

Cargar el dataset:
```python
import pandas as pd
url = "https://raw.githubusercontent.com/bigdatadatafan/datasets-clase/main/course_lead_scoring.csv"
df = pd.read_csv(url)
```

## Requisitos generales (cómo responder)
- Cuando se pida comprobar valores faltantes, sigue las reglas:
  - Categóricas: reemplazar NaN por la cadena `'NA'`.
  - Numéricas: reemplazar NaN por `0.0`.
- Si te piden la observación más frecuente (modo) de una columna, usa `df['col'].mode()[0]`.
- Para dividir los datos en 60%/20%/20% usar `train_test_split` dos veces y fijar `random_state=42`.
- Siempre elimina la columna objetivo `converted` de los DataFrames de características antes de entrenar.
- Para codificación de variables categóricas utiliza one-hot encoding (por ejemplo `pd.get_dummies()`), asegurándote de alinear columnas entre train/val/test.
- Para la selección de respuestas:
  - Si el problema indica un redondeo (p.ej. 2 decimales), redondea antes de comparar con las alternativas.
  - Si la respuesta resulta "entre dos opciones" sigue la regla indicada en la consigna (por ejemplo, seleccionar la opción más cercana o, si la instrucción específica otro criterio, aplicarlo).
  - Para la pregunta sobre C (regularización), si varias C dan la misma precisión, elegir la C más pequeña (tal como indica la consigna).

---

## Preparación de datos (pasos concretos)
1. Inspección y reemplazo de NaN:
```python
# Detectar tipos
num_cols = df.select_dtypes(include=['number']).columns.tolist()
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

# Reglas de relleno
df[num_cols] = df[num_cols].fillna(0.0)
df[cat_cols] = df[cat_cols].fillna('NA')
```

2. Modo (observación más frecuente) para la columna `industry`:
```python
modo_industry = df['industry'].mode()[0]
print("Modo de industry:", modo_industry)
```
- Respuesta a la pregunta sobre "¿Cuál es la observación más frecuente (modo) para la industria?" se obtiene con la línea anterior.

---

## División de datos (60%/20%/20%)
Usa `train_test_split` dos veces:
```python
from sklearn.model_selection import train_test_split
seed = 42

# separar X, y
X = df.drop(columns=['converted'])
y = df['converted']

# Primero: separar 60% train y 40% temp
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=y)

# Segundo: dividir temp en 50% val y 50% test -> 0.4 * 0.5 = 0.2
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp)

# Verificar proporciones aproximadas
len(X_train), len(X_val), len(X_test)
```
- Asegúrate de que `converted` no esté en `X_train`, `X_val`, `X_test`.

---

## Información mutua (mutual information) — Pregunta 3
Calcula la puntuación de información mutua entre `converted` y las variables categóricas usando solo el conjunto de entrenamiento y redondea a 2 decimales:

```python
from sklearn.feature_selection import mutual_info_classif
import numpy as np

# Seleccionar solo variables categóricas (ya rellenadas)
cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

# Para mutual_info_classif, convierte categorías a codificación numérica simple o usar get_dummies
# Opción: label encoding temporal (si no hay orden entre categorías) — aquí se codifica con get_dummies y luego agrupa por la original:
X_train_cat_encoded = pd.get_dummies(X_train[cat_cols], drop_first=False)

# Calcular mutual info entre y_train y cada variable original:
mi_scores = {}
for col in cat_cols:
    # convertir la columna a códigos numéricos temporales
    codes = X_train[col].astype('category').cat.codes
    mi = mutual_info_classif(codes.values.reshape(-1,1), y_train, discrete_features=True, random_state=seed)
    mi_scores[col] = round(mi[0], 2)

# Mostrar ordenadas
mi_scores_sorted = dict(sorted(mi_scores.items(), key=lambda x: x[1], reverse=True))
print(mi_scores_sorted)
```

- La variable con la puntuación más alta (según `mi_scores_sorted`) es la respuesta correcta.
- Redondea con `round(score, 2)` tal como pide la consigna.

---

## Regresión logística (Pregunta 4)
1. One-hot encoding: aplica `pd.get_dummies` sobre las columnas categóricas del conjunto de entrenamiento y alinea `X_val` y `X_test` a las mismas columnas:
```python
# One-hot en train
X_train_enc = pd.get_dummies(X_train, drop_first=False)

# Alinear validación y test a las columnas de train (añadir 0s donde falten)
X_val_enc = pd.get_dummies(X_val, drop_first=False).reindex(columns=X_train_enc.columns, fill_value=0)
X_test_enc = pd.get_dummies(X_test, drop_first=False).reindex(columns=X_train_enc.columns, fill_value=0)
```

2. Entrenar y evaluar:
```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

model = LogisticRegression(solver='liblinear', C=1.0, max_iter=1000, random_state=42)
model.fit(X_train_enc, y_train)

y_val_pred = model.predict(X_val_enc)
accuracy_val = accuracy_score(y_val, y_val_pred)
accuracy_val_rounded = round(accuracy_val, 2)
print("Accuracy validación (no redondeada):", accuracy_val)
print("Accuracy validación (2 decimales):", accuracy_val_rounded)
```
- Redondear a 2 decimales para comparar con las alternativas de la pregunta.

---

## Eliminación de características (feature removal) — Pregunta 5
En esta pregunta debes:
- Calcular la precisión original (sin eliminar) en validación (NO redondeada para la diferencia).
- Para cada característica "original" (por ejemplo: `'industry'`, `'employment_status'`, `'lead_score'`, etc.), excluir esa característica del conjunto de entrenamiento y validación, volver a codificar (one-hot) y entrenar de nuevo con los mismos parámetros.
- Registrar la precisión de cada modelo en validación y calcular la diferencia: diff = accuracy_original - accuracy_without_feature.

Notas importantes:
- Si la característica es categórica, debes eliminar todas las columnas dummy que provengan de esa característica.
- Mantén el proceso reproducible (seed).

Ejemplo de código para iterar características:
```python
# lista de features originales (antes de get_dummies)
original_features = X_train.columns.tolist()

# precisión original (sin eliminar columnas)
accuracy_original = accuracy_val  # del entrenamiento anterior (no redondeada)

results = {}
for feat in original_features:
    # Crear X_train_tmp, X_val_tmp sin la columna feat
    X_train_tmp = X_train.drop(columns=[feat])
    X_val_tmp = X_val.drop(columns=[feat])

    # One-hot y alinear con columnas resultantes de X_train_tmp
    X_train_tmp_enc = pd.get_dummies(X_train_tmp, drop_first=False)
    X_val_tmp_enc = pd.get_dummies(X_val_tmp, drop_first=False).reindex(columns=X_train_tmp_enc.columns, fill_value=0)

    # Entrenar nuevo modelo
    model_tmp = LogisticRegression(solver='liblinear', C=1.0, max_iter=1000, random_state=42)
    model_tmp.fit(X_train_tmp_enc, y_train)
    y_val_pred_tmp = model_tmp.predict(X_val_tmp_enc)
    acc_tmp = accuracy_score(y_val, y_val_pred_tmp)

    results[feat] = {
        'accuracy_without': acc_tmp,
        'difference': accuracy_original - acc_tmp
    }

# Mostrar resultados ordenados por diferencia (de menor a mayor)
results_sorted = dict(sorted(results.items(), key=lambda x: x[1]['difference']))
results_sorted
```

- La característica con la menor diferencia (puede ser negativa) es la menos útil según esta métrica. Esa opción corresponde a la respuesta.

---

## Regresión logística regularizada (tuning de C) — Pregunta 6
Probar C en: [0.01, 0.1, 1, 10, 100]. Entrena en training y evalúa en validación. Redondea la precisión a 3 decimales.

Código ejemplo:
```python
Cs = [0.01, 0.1, 1, 10, 100]
best = {'C': None, 'accuracy': -1}
scores = {}

for C in Cs:
    model_c = LogisticRegression(solver='liblinear', C=C, max_iter=1000, random_state=42)
    model_c.fit(X_train_enc, y_train)
    acc = accuracy_score(y_val, model_c.predict(X_val_enc))
    acc_rounded = round(acc, 3)
    scores[C] = acc_rounded

# decidir mejor C: elegir la precisión mayor; si empate, elegir la C más pequeña
max_acc = max(scores.values())
candidate_Cs = [C for C, a in scores.items() if a == max_acc]
chosen_C = min(candidate_Cs)

print("scores (3 decimales):", scores)
print("Mejor precisión:", max_acc, "con C =", chosen_C)
```

- Redondea las precisiones a 3 decimales (`round(acc, 3)`) para comparar con las opciones.
- Si varias C tienen la misma precisión, elige la C más pequeña (tal como pide la consigna).

---

## Resumen de pasos a ejecutar en el notebook
1. Cargar datos.
2. Rellenar NaN según reglas (categoriales -> 'NA', numéricas -> 0.0).
3. Mostrar el modo de `industry`.
4. Dividir los datos (60/20/20) con `random_state=42`.
5. Calcular mutual information (solo en `X_train`) entre `converted` y variables categóricas; redondear a 2 decimales y seleccionar la mayor.
6. One-hot encoding (alineando columnas entre train/val/test).
7. Entrenar LogisticRegression con parámetros indicados; calcular accuracy en validación y redondear a 2 decimales.
8. Realizar eliminación de características (entrenar sin cada feature original) y calcular la diferencia de precisión (usar precisión no redondeada para las diferencias); la característica con menor diferencia es la menos útil.
9. Evaluar distintos valores de C, redondear precisiones a 3 decimales y elegir la C que da mejor precisión; si empate, elegir la menor C.

---
