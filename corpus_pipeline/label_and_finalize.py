"""Fase 2 del pipeline del corpus: etiquetado del lote y registro en metadata.csv.

Toma los chunks revisados de <CORPUS_DIR>/preprocessed/, les asigna las etiquetas del hablante del
lote, los mueve a <CORPUS_DIR>/chunks/PAÍS/ACENTO/ y agrega una fila por chunk a
<CORPUS_DIR>/metadata.csv. País y acento se leen del nombre de cada archivo (los asignó la fase 1);
el resto de las etiquetas se pide una sola vez, porque todo el lote pertenece a un mismo hablante.

Rutas configurables con variables de entorno (las mismas de preprocess_audio.py):
    CORPUS_DIR  carpeta de trabajo (por omisión, ./corpus junto a este script)
    URLS_FILE   URLs del lote, que se registran como origen de cada chunk (por omisión, ./urls.txt)

Uso:
    python label_and_finalize.py
"""

import os
import re
import shutil

import pandas as pd
from pydub import AudioSegment

from audio_utils import CodigoInvalidoError, compute_speech_ratio, parse_country_accent_from_filename

# --- Rutas ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get('CORPUS_DIR', os.path.join(SCRIPT_DIR, 'corpus'))
PRE_DIR = os.path.join(BASE_DIR, 'preprocessed')       # chunks revisados que salen de la fase 1
FINAL_DIR = os.path.join(BASE_DIR, 'chunks')           # destino: chunks/PAÍS/ACENTO/
METADATA_FILE = os.path.join(BASE_DIR, 'metadata.csv')
URLS_FILE = os.environ.get('URLS_FILE', os.path.join(SCRIPT_DIR, 'urls.txt'))

# --- Catálogos de etiquetas del hablante ---
CATALOGOS = {
    'source': {'YT': 'YouTube', 'TT': 'TikTok', 'IG': 'Instagram/Reels', 'FB': 'Facebook Videos',
               'RG': 'Radio Garden', 'LOC': 'archivo local', 'TG': 'Telegram', 'TW': 'X/Twitter',
               'MIC': 'grabación propia', 'TV': 'noticias/TV en línea', 'WEB': 'sitio web genérico'},
    'gender': {'M': 'hombre', 'F': 'mujer', 'U': 'desconocido'},
    'noise_level': {'LOW': 'leve, no afecta la comprensión', 'MED': 'moderado', 'HIG': 'fuerte'},
    'device_type': {'MBL': 'móvil', 'PRO': 'estudio profesional', 'CMB': 'computadora/laptop',
                    'ENV': 'dispositivo ambiental', 'UNK': 'desconocido'},
}
PATRON_SPEAKER_ID = re.compile(r'SPK\d{3}')            # SPK seguido de tres dígitos, p. ej. SPK007

COLUMNAS = ['filename', 'country', 'accent', 'speaker_id', 'source', 'gender', 'noise_level',
            'device_type', 'duration_s', 'speech_ratio', 'url']


def ensure_dir(path: str):
    """Crea la carpeta y sus padres; exist_ok=True evita error si ya existe."""
    os.makedirs(path, exist_ok=True)


def load_existing_filenames() -> set:
    """Nombres de archivo ya registrados en metadata.csv (vacío si el archivo aún no existe)."""
    if not os.path.exists(METADATA_FILE):
        return set()
    return set(pd.read_csv(METADATA_FILE, usecols=['filename'], dtype=str)['filename'])


def leer_urls(ruta: str) -> str:
    """URLs del lote separadas por ' ; ' (una por línea en el archivo; se ignoran líneas vacías y con #).

    Devuelve una cadena vacía si el archivo no existe, por ejemplo cuando el audio se colocó a mano en raw/.
    """
    if not os.path.exists(ruta):
        return ''
    with open(ruta, 'r', encoding='utf-8-sig') as f:
        lineas = [linea.strip() for linea in f]
    return ' ; '.join(linea for linea in lineas if linea and not linea.startswith('#'))


def pedir_codigo(campo: str) -> str:
    """Pide un código del catálogo de 'campo' hasta recibir uno válido; acepta minúsculas."""
    opciones = ', '.join(f'{codigo} ({nombre})' for codigo, nombre in CATALOGOS[campo].items())
    while True:
        valor = input(f'{campo} [{opciones}]: ').strip().upper()
        if valor in CATALOGOS[campo]:
            return valor
        print(f"   '{valor}' no está en el catálogo de {campo}.")


def pedir_speaker_id() -> str:
    """Pide el identificador del hablante dentro de su acento hasta recibir uno con formato SPKnnn."""
    while True:
        valor = input('speaker_id (SPK y tres dígitos, p. ej. SPK001): ').strip().upper()
        if PATRON_SPEAKER_ID.fullmatch(valor):
            return valor
        print(f"   '{valor}' no tiene el formato SPKnnn.")


def agregar_a_metadata(fila: dict):
    """Agrega una fila a metadata.csv; escribe el encabezado solo si el archivo es nuevo.

    Se escribe una fila por chunk, justo después de moverlo, para que una interrupción no deje
    archivos en chunks/ sin su registro.
    """
    nuevo = not os.path.exists(METADATA_FILE)
    pd.DataFrame([fila], columns=COLUMNAS).to_csv(METADATA_FILE, index=False, mode='a', header=nuevo)


def label_and_finalize():
    """Etiqueta todos los chunks de PRE_DIR como un solo hablante y los registra en metadata.csv."""
    print('=== Fase 2: etiquetado y registro del lote ===\n')

    wav_files = sorted(f for f in os.listdir(PRE_DIR) if f.lower().endswith('.wav')) if os.path.isdir(PRE_DIR) else []
    if not wav_files:
        print(f'No hay chunks en {PRE_DIR} para etiquetar.')
        return
    print(f'Chunks por etiquetar: {len(wav_files)}')

    print('\nEtiquetas del hablante de este lote:')
    speaker_id = pedir_speaker_id()
    etiquetas = {campo: pedir_codigo(campo) for campo in CATALOGOS}
    url = leer_urls(URLS_FILE)

    ensure_dir(BASE_DIR)
    existentes = load_existing_filenames()
    registrados = 0

    for file in wav_files:
        if file in existentes:
            print(f'Ya registrado en metadata.csv; se omite: {file}')
            continue

        try:
            country_code, accent_code = parse_country_accent_from_filename(file)
        except CodigoInvalidoError as e:
            print(f'{file}: {e} Se omite para revisarlo a mano.')
            continue

        # Duración y proporción de voz se calculan sobre el chunk final, tal como queda en el corpus.
        src_path = os.path.join(PRE_DIR, file)
        audio = AudioSegment.from_wav(src_path)
        fila = {'filename': file, 'country': country_code, 'accent': accent_code, 'speaker_id': speaker_id,
                **etiquetas, 'duration_s': round(len(audio) / 1000, 2),
                'speech_ratio': round(compute_speech_ratio(audio), 3), 'url': url}

        dest_dir = os.path.join(FINAL_DIR, country_code, accent_code)
        ensure_dir(dest_dir)
        shutil.move(src_path, os.path.join(dest_dir, file))
        agregar_a_metadata(fila)
        registrados += 1
        print(f'Registrado: {file}')

    print(f'\nChunks registrados: {registrados} | metadata: {METADATA_FILE}')


if __name__ == '__main__':
    label_and_finalize()