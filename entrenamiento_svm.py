import os
import numpy as np
import pandas as pd  # Añadido para estructurar el reporte visual
import matplotlib.pyplot as plt  # Añadido para la generación de gráficas
import seaborn as sns  # Añadido para hacer las gráficas más estéticas
from sklearn.model_selection import train_test_split, learning_curve  # Añadido learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # Añadido confusion_matrix
from sklearn.decomposition import PCA  # Añadido para la proyección 2D
import joblib

# 1. Cargar los datos extraídos
directorio_modelos = "modelos"
ruta_X = os.path.join(directorio_modelos, "caracteristicas_X.npy")
ruta_y = os.path.join(directorio_modelos, "etiquetas_y.npy")

print("Cargando matrices de datos...")
X = np.load(ruta_X)
y = np.load(ruta_y)

print(f"Total de audios cargados: {X.shape[0]}")
print(f"Total de características por audio: {X.shape[1]}")

# 2. Dividir en conjunto de Entrenamiento (80%) y Prueba (20%)
# El parámetro stratify asegura que la proporción de palabras sea igual en ambos conjuntos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nAudios para entrenar: {X_train.shape[0]}")
print(f"Audios para evaluar: {X_test.shape[0]}")

# 3. Escalamiento de características (Estándarización matemática)
print("\nEscalando características (StandardScaler)...")
escalador = StandardScaler()
X_train_escalado = escalador.fit_transform(X_train)
X_test_escalado = escalador.transform(X_test) # Ojo: transformamos el test usando el ajuste del train

# 4. Definición y Entrenamiento del SVM
# Usamos un kernel Radial Basis Function (RBF) que es excelente para datos no lineales
modelo_svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)

print("\nEntrenando el modelo SVM (esto puede tomar unos segundos)...")
modelo_svm.fit(X_train_escalado, y_train)

# 5. Evaluación del Modelo
print("\nEvaluando el modelo con datos desconocidos...")
predicciones = modelo_svm.predict(X_test_escalado)

# Calcular métricas
exactitud = accuracy_score(y_test, predicciones)
print(f"\n>>> TASA DE ACIERTOS (Accuracy): {exactitud * 100:.2f}% <<<")

wer = np.mean(y_test != predicciones)
print(f"WER: {wer:.4f}")

print("\nReporte detallado por palabra:")
reporte_texto = classification_report(y_test, predicciones)
print(reporte_texto)

# --- NUEVA SECCIÓN: CREACIÓN DE CARPETAS, GUARDADO DE REPORTE TXT Y GRÁFICAS ---
print("\n[INFO] Generando y guardando reportes visuales...")

# Definición de las nuevas rutas solicitadas
directorio_resultados = "resultados_svm"
directorio_graficas = os.path.join(directorio_resultados, "graficas")

# Crear los directorios automáticamente si no existen
os.makedirs(directorio_graficas, exist_ok=True)

# Guardar el reporte detallado en un archivo .txt
ruta_reporte_txt = os.path.join(directorio_resultados, "reporte_clasificacion.txt")
with open(ruta_reporte_txt, "w", encoding="utf-8") as f:
    f.write("=== REPORTE DE CLASIFICACIÓN SVM ===\n")
    f.write(f"TASA DE ACIERTOS (Accuracy): {exactitud * 100:.2f}%\n\n")
    f.write(f"Accuracy: {exactitud:.4f}\n")
    f.write(f"WER: {wer:.4f}\n")
    f.write(reporte_texto)
print(f"-> Texto del reporte guardado en '{ruta_reporte_txt}'")

# Obtener las etiquetas únicas de las palabras de manera ordenada
etiquetas_unicas = sorted(list(set(y_test)))

# Gráfica A: Matriz de Confusión por palabra
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, predicciones, labels=etiquetas_unicas)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=etiquetas_unicas, yticklabels=etiquetas_unicas)
plt.title('Matriz de Confusión por Palabra')
plt.ylabel('Palabra Real')
plt.xlabel('Palabra Predicha')
plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'matriz_confusion.png'), dpi=300)
plt.close()

# Gráfica B: Proyección 2D de características usando PCA
plt.figure(figsize=(11, 8))
pca = PCA(n_components=2)
X_test_pca = pca.fit_transform(X_test_escalado)
for palabra in etiquetas_unicas:
    indices = y_test == palabra
    plt.scatter(X_test_pca[indices, 0], X_test_pca[indices, 1], label=str(palabra), alpha=0.7, edgecolors='k', s=40)
plt.title('Proyección 2D de las Características de Audio (PCA)')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.legend(title="Palabras", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'proyeccion_2d_pca.png'), dpi=300)
plt.close()

# Gráfica C: Reporte de Clasificación Visual (Mapa de calor de métricas)
plt.figure(figsize=(10, 6))
reporte_dict = classification_report(y_test, predicciones, output_dict=True)
df_reporte = pd.DataFrame(reporte_dict).T
# Filtramos solo las filas correspondientes a las palabras individuales para mayor claridad
df_palabras = df_reporte.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
sns.heatmap(df_palabras[['precision', 'recall', 'f1-score']], annot=True, cmap='RdYlGn', vmin=0, vmax=1)
plt.title('Métricas de Clasificación por Palabra')
plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'reporte_clasificacion_visual.png'), dpi=300)
plt.close()

# Gráfica D: Curva de Aprendizaje (Learning Curve)
print("Calculando curva de aprendizaje (esto puede tomar unos segundos)...")
plt.figure(figsize=(10, 6))
train_sizes, train_scores, test_scores = learning_curve(
    modelo_svm, X_train_escalado, y_train, cv=5, n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 5), random_state=42
)
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

plt.plot(train_sizes, train_mean, 'o-', color='r', label='Precisión Entrenamiento')
plt.plot(train_sizes, test_mean, 'o-', color='g', label='Precisión Validación Cruzada')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='r')
plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='g')
plt.title('Curva de Aprendizaje del Modelo')
plt.xlabel('Tamaño del Conjunto de Entrenamiento')
plt.ylabel('Precisión (Score)')
plt.legend(loc='best')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'curva_aprendizaje.png'), dpi=300)
plt.close()

print(f"-> Todas las gráficas se han guardado exitosamente en '{directorio_graficas}/'")

# 6. Guardar el modelo y el escalador para usarlos en vivo
# Modificado para guardar en la nueva carpeta 'resultados_svm' como lo preferías
ruta_modelo = os.path.join(directorio_resultados, "svm_modelo.pkl")
ruta_escalador = os.path.join(directorio_resultados, "escalador.pkl")

joblib.dump(modelo_svm, ruta_modelo)
joblib.dump(escalador, ruta_escalador)

print(f"\n¡Listo! Modelo guardado exitosamente en '{directorio_resultados}/'.")