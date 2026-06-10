import os
import numpy as np
import pandas as pd # Añadido para el reporte visual
import matplotlib.pyplot as plt # Añadido para gráficas
import seaborn as sns # Añadido para gráficas
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix # Añadido confusion_matrix
import joblib

# 1. Cargar los datos (Usamos los vectores 1D promediados)
directorio_modelos = "modelos"
ruta_X = os.path.join(directorio_modelos, "caracteristicas_X_svm.npy")
ruta_y = os.path.join(directorio_modelos, "etiquetas_y.npy")

print("Cargando matrices de datos para la Red Neuronal...")
X = np.load(ruta_X)
y_texto = np.load(ruta_y)

# 2. Codificación de etiquetas
# Las redes neuronales no entienden strings como 'down' o 'up', necesitan números (0 a 14)
codificador_etiquetas = LabelEncoder()
y_numerico = codificador_etiquetas.fit_transform(y_texto)
numero_clases = len(codificador_etiquetas.classes_)

# 3. Dividir datos y Escalar
X_train, X_test, y_train, y_test = train_test_split(X, y_numerico, test_size=0.2, random_state=42, stratify=y_numerico)

print("\nEscalando características...")
escalador = StandardScaler()
X_train_escalado = escalador.fit_transform(X_train)
X_test_escalado = escalador.transform(X_test)

# 4. Construcción de la Red Neuronal Feedforward
print("\nConstruyendo la arquitectura de la Red Neuronal Feedforward...")
modelo_nn = Sequential([
    Input(shape=(X_train_escalado.shape[1],)),
    Dense(128, activation='relu'),
    Dropout(0.3), # Previene el sobreajuste "apagando" neuronas al azar
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(numero_clases, activation='softmax') # Capa de salida: una probabilidad por cada palabra
])

# Compilar el modelo
modelo_nn.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

modelo_nn.summary()

# 5. Entrenamiento
print("\nIniciando el entrenamiento de la red (50 épocas)...")
historial = modelo_nn.fit(
    X_train_escalado, 
    y_train, 
    epochs=50, 
    batch_size=32, 
    validation_split=0.1, 
    verbose=1
)

# 6. Evaluación
print("\nEvaluando la red neuronal con datos desconocidos...")
predicciones_probabilidades = modelo_nn.predict(X_test_escalado)
# Nos quedamos con la neurona que arrojó la probabilidad más alta
predicciones = np.argmax(predicciones_probabilidades, axis=1) 

exactitud = accuracy_score(y_test, predicciones)
print(f"\n>>> TASA DE ACIERTOS (Accuracy) RED NEURONAL: {exactitud * 100:.2f}% <<<")

wer = np.mean(y_test != predicciones)
print(f"WER: {wer:.4f}")

# Convertir las predicciones numéricas de vuelta a texto para el reporte
y_test_texto = codificador_etiquetas.inverse_transform(y_test)
predicciones_texto = codificador_etiquetas.inverse_transform(predicciones)

print("\nReporte detallado por palabra:")
reporte_texto = classification_report(y_test_texto, predicciones_texto)
print(reporte_texto)

# --- NUEVA SECCIÓN: CREACIÓN DE CARPETAS, GUARDADO DE REPORTE TXT Y GRÁFICAS ---
print("\n[INFO] Generando y guardando reportes visuales...")

# Definición de las nuevas rutas
directorio_resultados = "resultados_NN"
directorio_graficas = os.path.join(directorio_resultados, "graficas")

# Crear los directorios automáticamente si no existen
os.makedirs(directorio_graficas, exist_ok=True)

# Guardar el reporte detallado en un archivo .txt
ruta_reporte_txt = os.path.join(directorio_resultados, "reporte_clasificacion.txt")
with open(ruta_reporte_txt, "w", encoding="utf-8") as f:
    f.write("=== REPORTE DE CLASIFICACIÓN RED NEURONAL ===\n")
    f.write(f"TASA DE ACIERTOS (Accuracy): {exactitud * 100:.2f}%\n\n")
    f.write(f"Accuracy: {exactitud:.4f}\n")
    f.write(f"WER: {wer:.4f}\n")
    f.write(reporte_texto)
print(f"-> Texto del reporte guardado en '{ruta_reporte_txt}'")

# Obtener las etiquetas únicas ordenadas para las gráficas
etiquetas_unicas = codificador_etiquetas.classes_

# Gráfica A: Matriz de Confusión por palabra
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test_texto, predicciones_texto, labels=etiquetas_unicas)
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=etiquetas_unicas, yticklabels=etiquetas_unicas)
plt.title('Matriz de Confusión por Palabra (Red Neuronal)')
plt.ylabel('Palabra Real')
plt.xlabel('Palabra Predicha')
plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'matriz_confusion_nn.png'), dpi=300)
plt.close()

# Gráfica B: Reporte de Clasificación Visual (Mapa de calor)
plt.figure(figsize=(10, 6))
reporte_dict = classification_report(y_test_texto, predicciones_texto, output_dict=True, zero_division=0)
df_reporte = pd.DataFrame(reporte_dict).T
df_palabras = df_reporte.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
sns.heatmap(df_palabras[['precision', 'recall', 'f1-score']], annot=True, cmap='RdPu', vmin=0, vmax=1)
plt.title('Métricas de Clasificación por Palabra (Red Neuronal)')
plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'reporte_clasificacion_visual_nn.png'), dpi=300)
plt.close()

# Gráfica C: Curvas de Entrenamiento (Loss y Accuracy)
plt.figure(figsize=(12, 5))

# Subplot 1: Precisión (Accuracy)
plt.subplot(1, 2, 1)
plt.plot(historial.history['accuracy'], label='Entrenamiento', color='blue')
plt.plot(historial.history['val_accuracy'], label='Validación', color='orange')
plt.title('Precisión del Modelo por Época')
plt.xlabel('Época')
plt.ylabel('Precisión (Accuracy)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Subplot 2: Pérdida (Loss)
plt.subplot(1, 2, 2)
plt.plot(historial.history['loss'], label='Entrenamiento', color='blue')
plt.plot(historial.history['val_loss'], label='Validación', color='orange')
plt.title('Pérdida (Loss) del Modelo por Época')
plt.xlabel('Época')
plt.ylabel('Pérdida (Cross-Entropy)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig(os.path.join(directorio_graficas, 'curvas_entrenamiento_nn.png'), dpi=300)
plt.close()

print(f"-> Todas las gráficas se han guardado exitosamente en '{directorio_graficas}/'")

# 7. Guardar el modelo y las herramientas de transformación
ruta_modelo_nn = os.path.join(directorio_resultados, "nn_modelo.keras")
ruta_escalador_nn = os.path.join(directorio_resultados, "escalador_nn.pkl")
ruta_codificador = os.path.join(directorio_resultados, "codificador_etiquetas.pkl")

modelo_nn.save(ruta_modelo_nn)
joblib.dump(escalador, ruta_escalador_nn)
joblib.dump(codificador_etiquetas, ruta_codificador)

print(f"\n¡Red Neuronal, escalador y codificador guardados exitosamente en '{directorio_resultados}'!")