"""Configuración y funciones compartidas por preprocess_audio.py y label_and_finalize.py.

Concentra en un solo lugar los parámetros de audio y del VAD, los códigos de país y acento, y el
formato de nombre de los chunks, para que ambas fases usen exactamente los mismos valores.
Este módulo solo se importa; no se ejecuta directamente.
"""

import numpy as np
import webrtcvad
from pydub import AudioSegment

# --- Audio y VAD ---
TARGET_RATE = 16000            # frecuencia de muestreo del corpus (Hz); la que espera XLS-R
VAD_FRAME_MS = 30              # duración de trama del VAD; WebRTC acepta 10, 20 o 30 ms
VAD_AGGRESSIVENESS = 2         # 0 (menos estricto) a 3 (más estricto) al clasificar una trama como voz
MIN_SPEECH_RATIO = 0.85        # proporción mínima de tramas con voz para conservar un chunk
PREPROCESS_VERSION = 'trim_long_silences_v3_smart_chunk'


def audiosegment_to_pcm16(audio_segment: AudioSegment) -> bytes:
    """Convierte el audio a mono, TARGET_RATE y PCM de 16 bits, el formato que recibe WebRTC VAD."""
    audio = audio_segment.set_frame_rate(TARGET_RATE).set_channels(1)
    samples = np.array(audio.get_array_of_samples()).astype(np.int16)
    return samples.tobytes()


def compute_speech_ratio(audio_segment: AudioSegment) -> float:
    """Fracción de tramas de VAD_FRAME_MS que WebRTC VAD clasifica como voz.

    La trama final incompleta se descarta. Devuelve 0.0 si el audio es más corto que una trama.
    """
    vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
    pcm_data = audiosegment_to_pcm16(audio_segment)
    frame_size = int(TARGET_RATE * VAD_FRAME_MS / 1000) * 2      # bytes por trama (2 bytes por muestra)

    n_frames = len(pcm_data) // frame_size
    if n_frames == 0:
        return 0.0
    n_voiced = sum(vad.is_speech(pcm_data[i * frame_size:(i + 1) * frame_size], TARGET_RATE)
                   for i in range(n_frames))
    return n_voiced / n_frames


# --- Códigos de acento y país ---
# Acento → país (código ISO 3166-1 alfa-3). 58 acentos de 21 países, agrupados por región.
ACCENT_TO_COUNTRY = {
    # Europa y África
    'ESN': 'ESP', 'ESC': 'ESP', 'ESM': 'ESP', 'ECA': 'ESP',
    'GNQ': 'GNQ',
    # Norteamérica
    'MNW': 'MEX', 'MNE': 'MEX', 'MCE': 'MEX', 'MSC': 'MEX', 'MSE': 'MEX',
    # Centroamérica
    'GOC': 'GTM', 'GOR': 'GTM',
    'SLV': 'SLV',
    'HNO': 'HND', 'HSU': 'HND', 'HMA': 'HND', 'HTR': 'HND',
    'NPA': 'NIC', 'NCN': 'NIC', 'NCR': 'NIC',
    'CRI': 'CRI',
    'PAN': 'PAN',
    # Caribe
    'CUB': 'CUB', 'CCE': 'CUB', 'COR': 'CUB',
    'DNO': 'DOM', 'DSU': 'DOM', 'DCE': 'DOM',
    'PRI': 'PRI',
    # Sudamérica
    'CCO': 'COL', 'CPA': 'COL', 'CSA': 'COL', 'CLL': 'COL',
    'VAN': 'VEN', 'VCA': 'VEN',
    'EAN': 'ECU', 'ECO': 'ECU', 'EAS': 'ECU',
    'PCO': 'PER', 'PSI': 'PER', 'PSE': 'PER',
    'BAN': 'BOL', 'BOR': 'BOL', 'BSU': 'BOL',
    'PUR': 'PRY', 'PIN': 'PRY',
    'CHN': 'CHL', 'CHC': 'CHL', 'CHS': 'CHL',
    'ABO': 'ARG', 'ALI': 'ARG', 'ACE': 'ARG', 'ACU': 'ARG', 'ANO': 'ARG', 'ADE': 'ARG', 'APA': 'ARG',
    'UUR': 'URY', 'UFN': 'URY',
}
ACCENT_CODES = set(ACCENT_TO_COUNTRY)
COUNTRY_CODES = set(ACCENT_TO_COUNTRY.values())


class CodigoInvalidoError(ValueError):
    """País o acento fuera del catálogo, o acento que no pertenece al país indicado."""


def resolve_country_accent(country_text: str, accent_text: str) -> tuple:
    """Valida país y acento contra el catálogo y devuelve (country_code, accent_code) en mayúsculas.

    Lanza CodigoInvalidoError si algún código no existe o si el acento pertenece a otro país,
    para que ningún archivo se guarde con una etiqueta incorrecta.
    """
    country_code = country_text.strip().upper()
    accent_code = accent_text.strip().upper()

    if country_code not in COUNTRY_CODES:
        raise CodigoInvalidoError(f"País no reconocido: '{country_text}'. Códigos válidos: {sorted(COUNTRY_CODES)}")
    if accent_code not in ACCENT_CODES:
        raise CodigoInvalidoError(f"Acento no reconocido: '{accent_text}'. Códigos válidos: {sorted(ACCENT_CODES)}")
    if ACCENT_TO_COUNTRY[accent_code] != country_code:
        raise CodigoInvalidoError(f"El acento '{accent_code}' pertenece a '{ACCENT_TO_COUNTRY[accent_code]}', "
                                  f"no a '{country_code}'.")
    return country_code, accent_code


# --- Nombre de archivo de los chunks ---
def build_chunk_filename(country_code: str, accent_code: str, uid: str, chunk_index: int) -> str:
    """Nombre de un chunk: PAÍS_ACENTO_uid_cN.wav (uid aleatorio; N = posición del chunk en su archivo)."""
    return f'{country_code}_{accent_code}_{uid}_c{chunk_index}.wav'


def parse_country_accent_from_filename(filename: str) -> tuple:
    """Extrae y valida (country_code, accent_code) de un nombre como 'MEX_MSE_1d4f4356_c0.wav'."""
    parts = filename.split('_')
    if len(parts) < 2:
        raise CodigoInvalidoError(f"Formato de nombre inesperado; no se puede extraer país y acento: '{filename}'")
    return resolve_country_accent(parts[0], parts[1])