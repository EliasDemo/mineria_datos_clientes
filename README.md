# 📊 Sistema de Segmentación y Predicción de Clientes

**Herramienta web interactiva para minería de datos, segmentación de clientes y modelado predictivo.**

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Latest-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Tabla de Contenidos

1. [Descripción General](#descripción-general)
2. [Características Principales](#características-principales)
3. [Tecnologías Utilizadas](#tecnologías-utilizadas)
4. [Instalación](#instalación)
5. [Ejecución](#ejecución)
6. [Manual de Usuario](#manual-de-usuario)
7. [Arquitectura del Sistema](#arquitectura-del-sistema)
8. [Guía Técnica](#guía-técnica)
9. [Solución de Problemas](#solución-de-problemas)
10. [Autor](#autor)

---

## 🎯 Descripción General

Sistema completo de **minería de datos y machine learning** diseñado para:

✅ Cargar y explorar datasets en CSV  
✅ Seleccionar automáticamente la variable objetivo  
✅ Preprocesar datos (limpieza, imputación, codificación)  
✅ Particionar datos sin **data leakage**  
✅ Entrenar modelos baseline para comparación  
✅ Segmentar clientes con **K-Means** y clustering jerárquico  
✅ Entrenar modelos de clasificación (Árbol, Forest, XGBoost, etc.)  
✅ Evaluar modelos con matriz de confusión, ROC, AUC  
✅ Comparar rendimiento de múltiples modelos  
✅ Hacer predicciones individuales  
✅ Generar informes gerenciales  

**Ideal para:** Analistas de datos, científicos de datos, equipos de marketing que necesitan segmentar clientes y predecir comportamiento.

---

## ✨ Características Principales

### 📂 Módulo 1: Carga de Datos
- Sube archivos CSV automáticamente
- Detección automática de tipos de datos
- Vista previa de datos
- Estadísticas descriptivas
- Identificación de valores faltantes
- Selección de variable objetivo

### 🔧 Módulo 2: Preprocesamiento
- Limpieza de nombres de columnas
- Eliminación de columnas vacías/constantes
- Detección de columnas numéricas y categóricas
- Imputación robusta de faltantes (mediana/moda)
- Codificación de variables categóricas
- Sin data leakage en escalamiento

### ⚖️ Módulo 3: Partición y Baseline
- División 70/15/15 (train/val/test) estratificada
- Escalamiento correcto sin data leakage
- Modelo baseline DummyClassifier
- Regresión logística baseline
- Comparación inicial de puntos de referencia

### 📊 Módulo 4: Segmentación (Clustering)
- **K-Means:** Agrupa clientes por similitud
- **Clustering Jerárquico:** Dendrograma interactivo
- **Silhouette Score:** Evalúa calidad de clústeres
- **Perfiles de clústeres:** Interpretación automática
- Visualización de distribuciones

### 🤖 Módulo 5: Clasificación Supervisada
Modelos disponibles:
- Árbol de Decisión (interpretable)
- Random Forest (estable, preciso)
- Gradient Boosting (secuencial)
- Regresión Logística (rápida)
- XGBoost (alto rendimiento)

Configuración personalizable:
- Profundidad máxima de árboles
- Número de estimadores
- Cross-Validation
- Balanceo de clases

### 📈 Módulo 6: Evaluación
- **Matriz de confusión** (VP, VN, FP, FN)
- **Métricas:** Accuracy, Precision, Recall, F1-Score, AUC
- **Curva ROC:** Visualización interactiva
- **Reporte de clasificación:** Detalles por clase
- **Comparativa de modelos:** Tabla ranking

### 🔮 Módulo 7: Predicción Individual
Ingresa datos de un cliente nuevo y obtén:
- Clase predicha
- Probabilidad de respuesta
- Nivel de prioridad
- Nivel de confianza
- Recomendación gerencial

### 📋 Módulo 8: Informe Gerencial
Resumen ejecutivo que traduce resultados técnicos a:
- Recomendaciones de negocio
- Impacto frente al baseline
- Plan de acción
- Limitaciones y consideraciones
- Conclusiones no-técnicas

---

## 🛠️ Tecnologías Utilizadas

```
Python              3.8+
Streamlit           1.0+
Pandas              1.3+
NumPy               1.20+
Scikit-learn        0.24+
Matplotlib          3.3+
Seaborn             0.11+
Plotly              5.0+
SciPy               1.7+
XGBoost             1.5+ (opcional)
Imbalanced-learn    0.8+ (opcional)
```

---

## 💻 Instalación

### Paso 1: Clonar o descargar el repositorio

```bash
git clone https://github.com/EliasDemo/mineria_datos_clientes.git
cd mineria_datos_clientes
```

### Paso 2: Crear entorno virtual

```bash
python -m venv .venv
```

### Paso 3: Activar entorno virtual

**En PowerShell (Windows):**
```powershell
.\.venv\Scripts\activate
```

**En Bash (Mac/Linux):**
```bash
source .venv/bin/activate
```

Deberías ver `(.venv)` en tu terminal.

### Paso 4: Instalar dependencias

```bash
pip install -r requirements.txt
```

### Paso 5: Verificar instalación

```bash
python -c "import streamlit, pandas, numpy, sklearn, plotly; print('✓ Entorno listo')"
```

---

## 🚀 Ejecución

Desde la carpeta del proyecto (con `.venv` activado):

```bash
streamlit run app.py
```

Debería abrir automáticamente en:
```
http://localhost:8501
```

Si no abre, copia y pega la URL en tu navegador.

---

## 📖 Manual de Usuario

### 🏠 Módulo 1: Inicio

**Pantalla de bienvenida** que muestra:
- Descripción del sistema
- Flujo recomendado de trabajo
- Instrucciones iniciales

**Próximo paso:** Ir a "Carga de Datos"

---

### 📂 Módulo 2: Carga de Datos

**Acciones:**

1. **Sube un archivo CSV**
   - Haz clic en "Browse files"
   - Selecciona tu CSV

2. **Revisa el análisis automático**
   - Tipos de datos (numéricos vs categóricos)
   - Valores faltantes por columna
   - Estadísticas descriptivas
   - Vista previa de filas

3. **Selecciona variable objetivo**
   - La columna que quieres **predecir**
   - Puede ser binaria (Sí/No) o multiclase (A/B/C)

**Ejemplos de variable objetivo válida:**
- `respondio_campana` (binaria)
- `compra` (binaria)
- `segment` (multiclase: Premium/Regular/Economico)
- `target` (binaria: 0/1)

**Próximo paso:** Ir a "Preprocesamiento"

---

### 🔧 Módulo 3: Preprocesamiento

El sistema **prepara automáticamente** los datos:

- ✅ Elimina filas con variable objetivo vacía
- ✅ Identifica variables predictoras (todas excepto objetivo)
- ✅ Elimina columnas constantes (no aportan info)
- ✅ Elimina columnas con >80% faltantes
- ✅ Convierte columnas numéricas robustamente
- ✅ Imputa faltantes numéricos (mediana)
- ✅ Imputa faltantes categóricos (moda)
- ✅ Codifica variables categóricas con LabelEncoder

**⚠️ Importante:** No escala aún (evita data leakage)

**Próximo paso:** Ir a "Partición y Baseline"

---

### ⚖️ Módulo 4: Partición y Baseline

**Qué hace el sistema:**

1. **Divide datos en 3 conjuntos:**
   - 🔵 **Entrenamiento (70%):** El modelo aprende aquí
   - 🟢 **Validación (15%):** Ajusta hiperparámetros
   - 🔴 **Prueba (15%):** Mide rendimiento real (una sola vez)

2. **Estratificación:** Preserva proporción de clases en cada conjunto

3. **Escalamiento correcto:**
   ```
   scaler.fit(X_train)           ✓ Ajusta con entrenamiento
   X_val = scaler.transform(...)  ✓ Aplica a validación
   X_test = scaler.transform(...) ✓ Aplica a prueba
   ```

4. **Modelos baseline:**
   - DummyClassifier (predice siempre clase mayoritaria)
   - Regresión Logística simple

**Interpretación del baseline:**
- Si baseline acierta 65%, un modelo con 66% es casi inútil
- Si baseline acierta 65%, un modelo con 85% sí aporta valor

**Próximo paso:** Ir a "Segmentación"

---

### 📊 Módulo 5: Segmentación

**Opción 1: K-Means**

El sistema:
- Prueba k=2 a 6
- Calcula Silhouette Score para cada k
- Elige k óptimo automáticamente
- Muestra distribución de clústeres

**Interpretación del Silhouette Score:**
- **Cercano a 1** = Clústeres bien separados ✓
- **Cercano a 0** = Clústeres solapados
- **Negativo** = Mala asignación de puntos

**Opción 2: Clustering Jerárquico**

Genera dendrograma que muestra:
- Cómo se agrupan los registros
- Distancia entre grupos
- Fusiones sucesivas

**Perfiles generados automáticamente:**
- Clientes Premium (alto valor)
- Clientes Frecuentes (compras habituales)
- Clientes Económicos (bajo presupuesto)
- Clientes Inactivos (no interactúan)

**Próximo paso:** Ir a "Clasificación"

---

### 🤖 Módulo 6: Clasificación

**Selecciona modelo(s) a entrenar:**

| Modelo | Ventajas | Desventajas |
|--------|----------|-------------|
| **Árbol de Decisión** | Interpretable | Tiende a sobreajuste |
| **Random Forest** | Estable, buen rendimiento | Menos interpretable |
| **Gradient Boosting** | Alto rendimiento | Más lento |
| **Regresión Logística** | Rápido, simple | Lineal |
| **XGBoost** | Optimizado, muy preciso | Requiere tuning |

**Configuración disponible:**
- Profundidad máxima del árbol
- Número de estimadores
- Cross-Validation
- Balanceo de clases

**Próximo paso:** Ir a "Evaluación"

---

### 📈 Módulo 7: Evaluación

**Selecciona modelo a evaluar** y visualiza:

**Matriz de Confusión:**
```
                Predicción
             Sí          No
Real Sí   [VP=81]    [FN=13]
Real No   [FP=11]    [VN=65]
```

**Métricas calculadas:**

| Métrica | Fórmula | Significado |
|---------|---------|------------|
| **Accuracy** | (VP+VN)/Total | % aciertos totales |
| **Precision** | VP/(VP+FP) | De lo que predije Sí, % correcto |
| **Recall** | VP/(VP+FN) | De lo que es Sí, % detectado |
| **F1-Score** | 2PR/(P+R) | Balance precision-recall (CLAVE) |
| **AUC** | Área bajo ROC | Capacidad de separar clases |

**Curva ROC:**
- X = Tasa falsos positivos
- Y = Tasa verdaderos positivos
- AUC cercano a 1 = Buen modelo
- AUC = 0.5 = Azar

**Próximo paso:** Ir a "Comparativa" o "Predicción Individual"

---

### 🔀 Módulo 8: Comparativa de Modelos

**Tabla con todos los modelos entrenados:**

| Modelo | Accuracy | Precision | Recall | F1 | AUC | CV |
|--------|----------|-----------|--------|----|----|----| 
| Log Reg | 0.859 | 0.848 | 0.769 | 0.806 | 0.915 | 0.81 |
| Árbol | 0.845 | 0.812 | 0.751 | 0.780 | 0.888 | 0.79 |
| **Forest** | **0.868** | **0.865** | **0.782** | **0.821** | **0.928** | **0.82** |

**El sistema:**
- ✅ Selecciona automáticamente el mejor por AUC
- ✅ Muestra interpretación de diferencias
- ⚠️ La decisión final debe considerar interpretabilidad, estabilidad, y explicabilidad

**Próximo paso:** Ir a "Predicción Individual" o "Informe Gerencial"

---

### 🔮 Módulo 9: Predicción Individual

**Ingresa datos de un cliente nuevo:**

1. Completa los campos de entrada
2. El sistema escala automáticamente
3. Obtén predicción en tiempo real

**Resultado muestra:**
- **Clase predicha:** Sí / No
- **Probabilidad:** % de confianza
- **Prioridad:** Alta / Media / Baja
- **Confianza:** Muy alta / Alta / Media / Baja
- **Recomendación:** Acciones a tomar

**Ejemplos de prioridad:**
```
Probabilidad ≥ 70%  → Prioridad ALTA (contactar primero)
Probabilidad 40-70% → Prioridad MEDIA (segunda tanda)
Probabilidad < 40%  → Prioridad BAJA (no prioritario)
```

---

### 📋 Módulo 10: Informe Gerencial

**Resumen ejecutivo traducido a lenguaje empresarial:**

Incluye:
- ✓ Mejor modelo seleccionado
- ✓ Métricas clave en términos simples
- ✓ Interpretación del impacto
- ✓ Comparación frente al baseline
- ✓ Plan de acción recomendado
- ✓ Limitaciones y consideraciones
- ✓ Conclusiones no-técnicas

**Ejemplo:**
```
"De 100 clientes identificados como 'alta probabilidad' por el modelo,
aproximadamente 88 son realmente clientes de alto valor.
De los 150 clientes de alto valor reales, el modelo detecta 78.

Recomendación: Usar el modelo para priorizar contactos de ventas,
reduciendo costo de campaña en 35% manteniendo 85% de ingresos."
```

---

## 🏗️ Arquitectura del Sistema

```
mineria_datos_clientes/
│
├── app.py                          # Punto de entrada Streamlit
├── requirements.txt                # Dependencias
├── README.md                       # Este archivo
│
├── config/
│   └── settings.py                 # Configuración global
│
├── src/                            # Módulos de lógica
│   ├── data_loader.py              # Carga y exploración
│   ├── preprocessing.py            # Limpieza y preparación
│   ├── partition.py                # Partición sin leakage
│   ├── clustering.py               # K-means y jerárquico
│   ├── models.py                   # Entrenamiento de modelos
│   ├── evaluation.py               # Matriz, ROC, métricas
│   ├── prediction.py               # Predicción individual
│   └── reports.py                  # Informe gerencial
│
├── ui/                             # Interfaz Streamlit
│   ├── styles.py                   # Estilos CSS/personalización
│   ├── sidebar.py                  # Barra lateral
│   └── components.py               # Componentes reutilizables
│
├── data/
│   ├── raw/                        # CSVs subidos
│   └── processed/                  # Datos preprocesados
│
├── outputs/
│   ├── models/                     # Modelos entrenados
│   ├── reports/                    # Informes generados
│   └── figures/                    # Gráficos y visualizaciones
│
└── notebooks/                      # Notebooks Jupyter (análisis)
```

---

## 🔬 Guía Técnica

### Data Leakage

**¿Qué es?**
Filtración accidental de información del test hacia el entrenamiento.

**Ejemplos incorrectos:**
```python
# ❌ MALO: Escala TODO antes de partir
scaler.fit(X)
X_scaled = scaler.transform(X)
X_train, X_test = train_test_split(X_scaled, ...)

# ❌ MALO: Usa información futura
df['dias_hasta_compra'] = df['fecha_compra'] - df['fecha_actual']
```

**Forma correcta (SISTEMA):**
```python
# ✓ CORRECTO: Particiona primero
X_train, X_test = train_test_split(X, ...)

# ✓ CORRECTO: Ajusta solo en train
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### Overfitting y Underfitting

**Overfitting:** Modelo aprende demasiado bien el training

Indicadores:
- Accuracy training = 95%, test = 60%
- Árbol muy profundo
- Muchas variables irrelevantes

Soluciones:
- Reducir profundidad del árbol
- Usar Random Forest
- Validación cruzada
- Más datos

**Underfitting:** Modelo es muy simple

Indicadores:
- Accuracy training = 60%, test = 58%
- Árbol muy poco profundo
- Relaciones no capturadas

Soluciones:
- Aumentar complejidad del modelo
- Agregar variables relevantes
- Menos regularización

### Matriz de Confusión Interpretada

```
Clasificación binaria (Sí/No):

                  Predicción
               Sí          No
Real Sí   [VP=81]     [FN=13]
Real No   [FP=11]     [VN=65]

VP (Verdaderos Positivos):
   - Real = Sí, Predicción = Sí ✓
   - El cliente SÍ compraría y lo predijimos correctamente

VN (Verdaderos Negativos):
   - Real = No, Predicción = No ✓
   - El cliente NO compraría y lo predijimos correctamente

FP (Falsos Positivos) - Error Tipo I:
   - Real = No, Predicción = Sí ✗
   - Contactamos al cliente pensando que compraría, pero no lo hace
   - Desperdicio de esfuerzo/dinero

FN (Falsos Negativos) - Error Tipo II:
   - Real = Sí, Predicción = No ✗
   - No contactamos pensando que no compraría, pero sí lo hubiera hecho
   - Pérdida de oportunidad de venta
```

### Métricas Explicadas

**Precision (Precisión)**
```
¿De los clientes que el modelo dice que COMPRARÁN, cuántos realmente compran?

Precision = 81 / (81 + 11) = 0.881 (88.1%)

Interpretación: Si el modelo predice que 100 clientes comprarán,
aproximadamente 88 realmente comprarán. 12 serán falsos positivos.
```

**Recall (Sensibilidad)**
```
¿De los clientes que REALMENTE COMPRAN, cuántos detecta el modelo?

Recall = 81 / (81 + 13) = 0.862 (86.2%)

Interpretación: Si hay 100 clientes que realmente compran,
el modelo detecta 86. Se escapan 14 oportunidades.
```

**F1-Score**
```
Balance entre Precision y Recall.

F1 = 2 * (Precision * Recall) / (Precision + Recall) = 0.821

Es la métrica MÁS importante cuando:
- El dataset está desbalanceado
- Ambos tipos de error (FP y FN) tienen costo similar
```

**AUC (Area Under Curve)**
```
Capacidad del modelo para separar las dos clases.

AUC = 0.928 (92.8%)

Rango:
- AUC = 1.0  → Modelo perfecto
- AUC = 0.9+ → Excelente
- AUC = 0.8+ → Bueno
- AUC = 0.7+ → Aceptable
- AUC = 0.5  → Modelo aleatorio
- AUC < 0.5  → Peor que azar (probablemente error)
```

---

## 🆘 Solución de Problemas

### Error: "Streamlit pide correo al iniciar"

**Solución:**
Presiona `Enter` sin escribir correo. Se puede usar sin autenticación.

---

### Error: "No abre el navegador"

**Solución:**
Abre manualmente:
```
http://localhost:8501
```

---

### Error: "ModuleNotFoundError: No module named 'xgboost'"

**Solución:**
XGBoost es opcional. Instálalo con:
```bash
pip install xgboost
```

O el sistema continúa funcionando sin él.

---

### Error: "ModuleNotFoundError: No module named 'imblearn'"

**Solución:**
Instala imbalanced-learn:
```bash
pip install imbalanced-learn
```

---

### Error: "No detecta el intérprete correcto en VS Code"

**Solución:**
1. `Ctrl + Shift + P`
2. Escribe: `Python: Select Interpreter`
3. Elige: `.venv\Scripts\python.exe`

---

### Error: "app.py se detiene después de cargar datos"

**Solución:**
- Verifica que el CSV sea válido (separador `;` o `,`)
- Elimina columnas completamente vacías
- Verifica que haya al menos 50 filas
- Recarga la página Streamlit (F5)

---

### El modelo no entrena

**Causas posibles:**
- Variable objetivo muy desbalanceada (100% clase A, 0% clase B)
- Menos de 20 registros en alguna clase
- Todas las variables son categóricas (sin varianza numérica)

**Solución:**
- Verifica distribución de la variable objetivo
- Usa dataset más grande o balanceado
- Asegúrate que haya al menos algunas variables numéricas

---

## 📚 Recomendaciones de Uso

Para obtener los mejores resultados:

1. ✅ **Usa datasets limpios** - Sin datos claramente erróneos
2. ✅ **Variable objetivo categórica** - Binaria o multiclase, no numérica continua
3. ✅ **Evita información futura** - No incluyas variables que "dependen" de la variable objetivo
4. ✅ **Verifica balance de clases** - Si 95% es clase A y 5% clase B, usa balanceo de clases
5. ✅ **Siempre compara contra baseline** - Si el modelo no lo supera, no sirve
6. ✅ **Analiza matriz de confusión** - No solo mires accuracy
7. ✅ **Considera costo de negocio** - ¿Qué cuesta más: FP o FN?
8. ✅ **Valida con datos nuevos** - Antes de usarlo en producción
9. ✅ **Reentrena periódicamente** - El comportamiento del cliente cambia
10. ✅ **Documenta experimentos** - Qué probaste, qué funcionó, qué no

---

## 📝 Comandos Principales

```bash
# Crear entorno virtual
python -m venv .venv

# Activar entorno (Windows PowerShell)
.\.venv\Scripts\activate

# Activar entorno (Mac/Linux)
source .venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar aplicación
streamlit run app.py

# Ver versiones instaladas
pip list

# Desactivar entorno
deactivate
```

---

## 📄 Estructura de un Archivo CSV Válido

```csv
edad,ingreso,compra_anterior,llamadas_soporte,contrato,respondio_campana
25,2500,si,2,mensual,no
32,4200,si,5,anual,si
28,3100,no,1,mensual,no
45,6200,si,8,bianual,si
...
```

**Requisitos:**
- ✓ Encabezados de columnas en primera fila
- ✓ Separador consistente (`;` o `,`)
- ✓ Al menos 50 filas
- ✓ Variable objetivo debe tener valores (no todo vacío)
- ✓ No incluir columnas ID/índice

---

## 🤝 Contribuciones

Para reportar errores o sugerir mejoras:

1. Fork el repositorio
2. Crea rama: `git checkout -b feature/mejora`
3. Commit: `git commit -m "Descripción del cambio"`
4. Push: `git push origin feature/mejora`
5. Pull Request

---

## 📧 Soporte

Para preguntas o problemas:
- Abre un **Issue** en GitHub
- Revisa la sección [Solución de Problemas](#solución-de-problemas)
- Consulta el [Manual de Usuario](#manual-de-usuario)

---

## 📄 Licencia

MIT License - Ver archivo LICENSE para más detalles.

---

## 👨‍💼 Autor

**Proyecto Académico de Minería de Datos**

Universidad Peruana Unión (UPeU)  
Escuela Profesional de Ingeniería de Sistemas  
Año: 2025

---

## 🙏 Agradecimientos

- **Scikit-learn** - Modelos de machine learning
- **Streamlit** - Framework web interactivo
- **Plotly** - Visualizaciones interactivas
- **Pandas** - Manipulación de datos
- **Matplotlib & Seaborn** - Visualizaciones estáticas

---

**Última actualización:** Enero 2025

**Versión:** 1.0.0

---

<div align="center">

Made with ❤️ for Data Science

⭐ Si te fue útil, dale una estrella en GitHub ⭐

</div>