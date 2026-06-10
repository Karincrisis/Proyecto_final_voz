import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import wiener, resample
from python_speech_features import mfcc


directorio_data = "data"
directorio_modelos = "modelos"
os.makedirs(directorio_modelos, exist_ok=True)

FRECUENCIA_MUESTREO = 16000
NUM_MFCC = 20

# Inicialización de las listas duales
X_svm = [] # Vectores 1D (Promedios para SVM y Feedforward)
X_hmm = [] # Matrices 2D (Secuencias temporales para HMM)
y = []

print("Iniciando Pipeline de Preprocesamiento Universal...\n")

carpetas_palabras = [d for d in os.listdir(directorio_data) if os.path.isdir(os.path.join(directorio_data, d))]

for palabra in carpetas_palabras:
    ruta_carpeta = os.path.join(directorio_data, palabra)
    archivos_wav = [f for f in os.listdir(ruta_carpeta) if f.endswith('.wav')]
    
    print(f"Procesando clase '{palabra}' ({len(archivos_wav)} audios)...")
    
    for i, archivo in enumerate(archivos_wav, start=1):
        # Imprimir progreso cada 50 audios para no saturar la consola
        if i % 50 == 0 or i == 1:
            print(f"[{palabra}] {i}/{len(archivos_wav)}")

        ruta_audio = os.path.join(ruta_carpeta, archivo)
        
        try:
            # 1. Lectura
            sr_original, audio_crudo = wavfile.read(ruta_audio)
            audio = audio_crudo.astype(np.float32) / 32768.0

            # 2. PREPROCESAMIENTO
            # a) Conversión a mono
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
                
            # b) Conversión a 16 kHz usando SciPy
            if sr_original != FRECUENCIA_MUESTREO:
                numero_muestras = int(len(audio) * float(FRECUENCIA_MUESTREO) / sr_original)
                audio = resample(audio, numero_muestras)

            # c) Filtro de Wiener con dithering anti-congelamiento
            audio += np.random.normal(0, 1e-8, audio.shape)
            audio_filtrado = wiener(audio)
            audio_filtrado = np.nan_to_num(audio_filtrado)

            # d) Normalización de amplitud
            max_val = np.max(np.abs(audio_filtrado))
            if max_val > 0:
                audio_normalizado = audio_filtrado / max_val
            else:
                audio_normalizado = audio_filtrado

            # 3. EXTRACCIÓN DE CARACTERÍSTICAS
            # mfcc de python_speech_features devuelve una matriz (frames, features)
            mfccs_matriz = mfcc(audio_normalizado, samplerate=FRECUENCIA_MUESTREO, numcep=NUM_MFCC)
            
            # --- ALMACENAMIENTO DUAL ---
            # Guardamos la secuencia intacta para el modelo clásico probabilístico
            X_hmm.append(mfccs_matriz)
            
            # Calculamos y guardamos el promedio 1D para SVM y Feedforward
            vector_caracteristicas = np.mean(mfccs_matriz, axis=0)
            X_svm.append(vector_caracteristicas)
            
            y.append(palabra)
            
        except Exception as e:
            print(f"Error procesando {archivo}: {e}")

# Guardado
print("\nTransformando listas a matrices (Arrays de NumPy)...")
X_svm = np.array(X_svm)
y = np.array(y)

# Para HMM necesitamos un array de objetos debido a las duraciones variables
X_hmm = np.array(X_hmm, dtype=object) 

print(f"Dimensión de características SVM/Feedforward (X_svm): {X_svm.shape}")
print(f"Dimensión de características HMM (X_hmm): {X_hmm.shape}")
print(f"Dimensión de etiquetas (y): {y.shape}")

np.save(os.path.join(directorio_modelos, "caracteristicas_X_svm.npy"), X_svm)
np.save(os.path.join(directorio_modelos, "caracteristicas_X_hmm.npy"), X_hmm, allow_pickle=True)
np.save(os.path.join(directorio_modelos, "etiquetas_y.npy"), y)

print(f"\nPipeline de extracción completado. Guardado en '{directorio_modelos}'.")