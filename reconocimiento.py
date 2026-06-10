import os
import random
import warnings
import numpy as np
from scipy.io import wavfile
from scipy.signal import wiener, resample
from python_speech_features import mfcc
import joblib
import tensorflow as tf

# Configuraciones iniciales para limpiar la consola
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Variables globales y rutas
FRECUENCIA_MUESTREO = 16000
NUM_MFCC = 20

carpeta_svm = "resultados_svm" 
carpeta_hmm = "resultados_hmm"
carpeta_nn = "resultados_nn"
directorio_dataset = "data"

print("Iniciando sistema...")
print("Cargando los tres modelos (SVM, HMM y Red Neuronal)...")

# 1. Cargar SVM
try:
    svm_modelo = joblib.load(os.path.join(carpeta_svm, "svm_modelo.pkl"))
    escalador_svm = joblib.load(os.path.join(carpeta_svm, "escalador.pkl"))
except Exception as e:
    print(f"Error cargando SVM: {e}")

# 2. Cargar HMM
try:
    hmm_modelos = joblib.load(os.path.join(carpeta_hmm, "hmm_modelos.pkl"))
except Exception as e:
    print(f"Error cargando HMM: {e}")

# 3. Cargar Red Neuronal
try:
    nn_modelo = tf.keras.models.load_model(os.path.join(carpeta_nn, "nn_modelo.keras"))
    escalador_nn = joblib.load(os.path.join(carpeta_nn, "escalador_nn.pkl"))
    codificador = joblib.load(os.path.join(carpeta_nn, "codificador_etiquetas.pkl"))
except Exception as e:
    print(f"Error cargando Red Neuronal: {e}")


def procesar_audio_nuevo(ruta_audio):
    """Aplica la tuberia de limpieza y devuelve las dos versiones de caracteristicas."""
    sr_original, audio_crudo = wavfile.read(ruta_audio)
    audio = audio_crudo.astype(np.float32) / 32768.0

    # Convertir a mono si es estereo
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
        
    # Remuestreo si es necesario
    if sr_original != FRECUENCIA_MUESTREO:
        numero_muestras = int(len(audio) * float(FRECUENCIA_MUESTREO) / sr_original)
        audio = resample(audio, numero_muestras)

    # Agregar ruido minimo para evitar divisiones por cero y aplicar filtro Wiener
    audio += np.random.normal(0, 1e-8, audio.shape)
    audio_filtrado = wiener(audio)
    audio_filtrado = np.nan_to_num(audio_filtrado)

    # Normalizacion
    max_val = np.max(np.abs(audio_filtrado))
    if max_val > 0:
        audio_normalizado = audio_filtrado / max_val
    else:
        audio_normalizado = audio_filtrado

    # Extraccion de MFCCs
    mfccs_matriz = mfcc(audio_normalizado, samplerate=FRECUENCIA_MUESTREO, numcep=NUM_MFCC)
    
    # Preparamos las dos formas de datos requeridas por los distintos modelos
    secuencia_2d = mfccs_matriz
    vector_1d = np.mean(mfccs_matriz, axis=0).reshape(1, -1)
    
    return vector_1d, secuencia_2d


def predecir(ruta_audio):
    """Pasa el audio procesado por los tres modelos y muestra el resultado."""
    print(f"\n--- Analizando archivo: {os.path.basename(ruta_audio)} ---")
    vector_1d, secuencia_2d = procesar_audio_nuevo(ruta_audio)
    
    # 1. Prediccion SVM
    vector_svm_esc = escalador_svm.transform(vector_1d)
    pred_svm = svm_modelo.predict(vector_svm_esc)[0]
    
    # 2. Prediccion HMM
    mejor_score = -np.inf
    pred_hmm = None
    for palabra, modelo in hmm_modelos.items():
        try:
            score = modelo.score(secuencia_2d)
            if score > mejor_score:
                mejor_score = score
                pred_hmm = palabra
        except:
            pass
            
    # 3. Prediccion Red Neuronal
    vector_nn_esc = escalador_nn.transform(vector_1d)
    probs_nn = nn_modelo.predict(vector_nn_esc, verbose=0)
    indice_nn = np.argmax(probs_nn, axis=1)[0]
    pred_nn = codificador.inverse_transform([indice_nn])[0]
    
    # Resultados
    print(f"Veredicto SVM:          {pred_svm.upper()}")
    print(f"Veredicto HMM Clasico:  {pred_hmm.upper() if pred_hmm else 'INDECISO'}")
    print(f"Veredicto Red Neuronal: {pred_nn.upper()}")


def menu_interactivo():
    """Muestra un menu en consola para seleccionar la carpeta a probar."""
    if not os.path.exists(directorio_dataset):
        print(f"\nError: No se encontro el directorio principal: {directorio_dataset}")
        print("Asegurate de que la carpeta 'data' este en el mismo lugar que este script.")
        return

    # Leer las carpetas y ordenarlas alfabeticamente
    carpetas_palabras = sorted([c for c in os.listdir(directorio_dataset) 
                                if os.path.isdir(os.path.join(directorio_dataset, c))])

    if not carpetas_palabras:
        print("\nNo se encontraron subcarpetas con palabras en el directorio.")
        return

    while True:
        print("\n" + "="*35)
        print("     MENU DE PRUEBA DE AUDIOS     ")
        print("="*35)
        
        for i, palabra in enumerate(carpetas_palabras):
            print(f"[{i + 1}] {palabra}")
        print("[0] Salir del programa")
        
        opcion = input("\nIngresa el numero de la palabra que deseas probar: ")
        
        if opcion == '0':
            print("\nSaliendo del programa. Terminado.")
            break
            
        try:
            indice = int(opcion) - 1
            if 0 <= indice < len(carpetas_palabras):
                palabra_seleccionada = carpetas_palabras[indice]
                ruta_carpeta = os.path.join(directorio_dataset, palabra_seleccionada)
                
                # Buscar archivos .wav en la carpeta seleccionada
                archivos_audio = sorted([a for a in os.listdir(ruta_carpeta) if a.endswith('.wav')])
                
                if archivos_audio:
                    # Seleccionar un archivo de la lista para la prueba
                    primer_archivo = random.choice(archivos_audio)
                    ruta_completa_audio = os.path.join(ruta_carpeta, primer_archivo)
                    
                    print(f"\n>>> Carpeta seleccionada: {palabra_seleccionada.upper()} <<<")
                    predecir(ruta_completa_audio)
                else:
                    print(f"\nLa carpeta '{palabra_seleccionada}' esta vacia o no tiene archivos .wav")
            else:
                print("\nOpcion invalida. Por favor ingresa un numero de la lista.")
        except ValueError:
            print("\nEntrada no valida. Por favor ingresa un numero.")


if __name__ == "__main__":
    menu_interactivo()