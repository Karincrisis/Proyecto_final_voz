import os
import warnings
import numpy as np
import pandas as pd # Añadido para el reporte visual
import matplotlib.pyplot as plt # Añadido para gráficas
import seaborn as sns # Añadido para gráficas
from sklearn.model_selection import train_test_split
from hmmlearn import hmm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix # Añadido confusion_matrix
import joblib

# Ignorar advertencias de convergencia de hmmlearn para mantener la consola limpia
warnings.filterwarnings("ignore")

# 1. Cargar las secuencias temporales
directorio_modelos = "modelos"
ruta_X = os.path.join(directorio_modelos, "caracteristicas_X_hmm.npy")
ruta_y = os.path.join(directorio_modelos, "etiquetas_y.npy")

print("Cargando matrices secuenciales...")
# allow_pickle=True es obligatorio porque es un array de matrices de longitud variable
X = np.load(ruta_X, allow_pickle=True)
y = np.load(ruta_y)

print(f"Total de audios cargados: {X.shape[0]}")

# 2. Dividir en Entrenamiento (80%) y Prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

palabras_unicas = np.unique(y)
modelos_hmm = {}

print("\nEntrenando 15 Modelos Ocultos de Markov (GMM-HMM)...")

# 3. Entrenar un modelo experto por cada palabra
for palabra in palabras_unicas:
    print(f" -> Ajustando modelo para: {palabra}")
    
    # Extraer todas las secuencias que corresponden a esta palabra
    indices = np.where(y_train == palabra)[0]
    X_palabra = X_train[indices]
    
    # hmmlearn requiere una sola matriz apilada y una lista con la longitud original de cada audio
    longitudes = [len(secuencia) for secuencia in X_palabra]
    X_concat = np.vstack(X_palabra) # Apilar verticalmente
    
    # Configurar el modelo: 5 estados ocultos fonéticos (ej. silencio-inicio-medio-fin-silencio)
    modelo = hmm.GaussianHMM(n_components=5, covariance_type="diag", n_iter=100, random_state=42)
    
    # Entrenar
    modelo.fit(X_concat, longitudes)
    modelos_hmm[palabra] = modelo

print("\nModelos entrenados. Iniciando fase de evaluación...\n")

# 4. Evaluación: Que gane el modelo con mayor probabilidad
predicciones = []

for i, secuencia_test in enumerate(X_test):
    mejor_score = -np.inf
    mejor_palabra = None
    
    # Probar el audio contra los 15 modelos
    for palabra, modelo in modelos_hmm.items():
        try:
            # .score() devuelve el log-likelihood (la probabilidad matemática)
            score = modelo.score(secuencia_test)
            if score > mejor_score:
                mejor_score = score
                mejor_palabra = palabra
        except:
            # Si un modelo falla al puntuar por matrices singulares, lo ignoramos para este audio
            pass
            
    predicciones.append(mejor_palabra)

# 5. Resultados Estadísticos
exactitud = accuracy_score(y_test, predicciones)
print(f">>> TASA DE ACIERTOS (Accuracy) HMM: {exactitud * 100:.2f}% <<<")

wer = np.mean(y_test != np.array(predicciones))
print(f"WER: {wer:.4f}")

print("\nReporte detallado por palabra:")
reporte_texto = classification_report(y_test, predicciones)
print(reporte_texto)

# --- NUEVA SECCIÓN: CREACIÓN DE CARPETAS, GUARDADO DE REPORTE TXT Y GRÁFICAS ---
print("\n[INFO] Generando y guardando reportes visuales...")

# Definición de las nuevas rutas solicitadas
directorio_resultados = "resultados_HMM"
directorio_graficas = os.path.join(directorio_resultados, "graficas")

# Crear los directorios automáticamente si no existen
os.makedirs(directorio_graficas, exist_ok=True)

# Guardar el reporte detallado en un archivo .txt
ruta_reporte_txt = os.path.join(directorio_resultados, "reporte_clasificacion.txt")
with open(ruta_reporte_txt, "w", encoding="utf-8") as f:
    f.write("=== REPORTE DE CLASIFICACIÓN HMM ===\n")
    f.write(f"TASA DE ACIERTOS (Accuracy): {exactitud * 100:.2f}%\n\n")
    f.write(f"Accuracy: {exactitud:.4f}\n")
    f.write(f"WER: {wer:.4f}\n")
    f.write(reporte_texto)
print(f"-> Texto del reporte guardado en '{ruta_reporte_txt}'")

# Obtener las etiquetas únicas ordenadas para las gráficas
etiquetas_unicas = sorted(list(palabras_unicas))

# Gráfica A: Matriz de Confusión por palabra
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, predicciones, labels=etiquetas_unicas)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=etiquetas_unicas, yticklabels=etiquetas_unicas)
plt.title('Matriz de Confusión por Palabra (HMM)')
plt.ylabel('Palabra Real')
plt.xlabel('Palabra Predicha')
plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'matriz_confusion_hmm.png'), dpi=300)
plt.close()

# Gráfica B: Reporte de Clasificación Visual (Mapa de calor)
plt.figure(figsize=(10, 6))
reporte_dict = classification_report(y_test, predicciones, output_dict=True, zero_division=0)
df_reporte = pd.DataFrame(reporte_dict).T
df_palabras = df_reporte.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
sns.heatmap(df_palabras[['precision', 'recall', 'f1-score']], annot=True, cmap='YlGnBu', vmin=0, vmax=1)
plt.title('Métricas de Clasificación por Palabra (HMM)')
plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'reporte_clasificacion_visual_hmm.png'), dpi=300)
plt.close()

# Gráfica C: Curva de Convergencia de los Modelos HMM
# Graficaremos la historia del Log-Likelihood para ver cómo aprendieron los modelos
plt.figure(figsize=(12, 8))
for palabra, modelo in modelos_hmm.items():
    # hmmlearn guarda la historia de convergencia en el atributo monitor_.history
    if hasattr(modelo, 'monitor_') and len(modelo.monitor_.history) > 0:
        plt.plot(modelo.monitor_.history, label=palabra, alpha=0.7)

plt.title('Curva de Convergencia del Entrenamiento (Log-Likelihood por Iteración)')
plt.xlabel('Iteraciones del Algoritmo EM')
plt.ylabel('Log-Likelihood (Mayor es mejor)')
plt.legend(title="Modelos por Palabra", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'curvas_convergencia_hmm.png'), dpi=300)
plt.close()

print(f"-> Todas las gráficas se han guardado exitosamente en '{directorio_graficas}/'")

# 6. Guardar el diccionario de modelos
ruta_modelo_guardado = os.path.join(directorio_resultados, "hmm_modelos.pkl")
joblib.dump(modelos_hmm, ruta_modelo_guardado)

print(f"\n¡Diccionario de modelos HMM guardado en '{directorio_resultados}'!")