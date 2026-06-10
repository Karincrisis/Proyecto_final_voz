import os
import tarfile

# 1. Configuración inicial
archivo_tar = "speech_commands_v0.02.tar.gz" 
directorio_salida = "data"                   

palabras_objetivo = [
    'down', 'go', 'left', 'no', 'off', 
    'on', 'right', 'stop', 'up', 'yes', 
    'zero', 'one', 'two', 'three', 'four'
]

limite_audios = 300
contadores = {palabra: 0 for palabra in palabras_objetivo}

# 2. Crear las carpetas de salida
for palabra in palabras_objetivo:
    os.makedirs(os.path.join(directorio_salida, palabra), exist_ok=True)

print("Iniciando extracción controlada...")

# 3. Leer el archivo comprimido
with tarfile.open(archivo_tar, "r:gz") as tar:
    for miembro in tar.getmembers():
        if not miembro.name.endswith('.wav'):
            continue
        nombre_limpio = miembro.name
        if nombre_limpio.startswith('./'):
            nombre_limpio = nombre_limpio[2:]
            
        partes_ruta = nombre_limpio.split('/')
        
        # se guarda la carpeta y el archivo
        if len(partes_ruta) != 2:
            continue
            
        palabra, nombre_archivo = partes_ruta
        
        if palabra in palabras_objetivo and contadores[palabra] < limite_audios:
            miembro.name = nombre_archivo 
            tar.extract(miembro, path=os.path.join(directorio_salida, palabra))
            contadores[palabra] += 1
            
        if all(contador == limite_audios for contador in contadores.values()):
            print("¡Se logró capturar 300 audios para todas las carpetas!")
            break

print("Proceso terminado. Audios guardados en 'data/'.")