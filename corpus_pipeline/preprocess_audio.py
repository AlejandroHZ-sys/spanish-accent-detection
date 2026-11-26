"""Fase 1 del pipeline del corpus: descarga, preprocesamiento y segmentación en chunks.

Flujo por archivo de entrada:
    descarga (yt-dlp, opcional) → conversión a WAV mono 16 kHz (ffmpeg) → normalización de pico →
    recorte de silencios largos → segmentación en chunks de 8 a 16 s cortando en pausas (WebRTC VAD) →
    filtro por duración mínima y proporción de voz → exportación como PAÍS_ACENTO_uid_cN.wav

Todos los archivos de una ejecución reciben el mismo país y acento, por lo que cada lote debe
contener audio de un solo hablante. Los chunks quedan en <CORPUS_DIR>/preprocessed/ para revisarse
antes de ejecutar label_and_finalize.py.

Rutas configurables con variables de entorno:
    CORPUS_DIR     carpeta de trabajo (por omisión, ./corpus junto a este script)
    URLS_FILE      lista de URLs a descargar, una por línea (por omisión, ./urls.txt)
    YTDLP_COOKIES  archivo de cookies en formato Netscape para yt-dlp (opcional)

Uso:
    python preprocess_audio.py
"""

import os
import shutil
import subprocess
import uuid

import webrtcvad
from pydub import AudioSegment, effects
from pydub.silence import detect_nonsilent

from audio_utils import (
    MIN_SPEECH_RATIO, PREPROCESS_VERSION, TARGET_RATE, VAD_AGGRESSIVENESS, VAD_FRAME_MS,
    CodigoInvalidoError, audiosegment_to_pcm16, build_chunk_filename, compute_speech_ratio,
    resolve_country_accent,
)

# --- Rutas ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get('CORPUS_DIR', os.path.join(SCRIPT_DIR, 'corpus'))
RAW_DIR = os.path.join(BASE_DIR, 'raw')                # archivos descargados o colocados a mano
RAW_DONE_DIR = os.path.join(BASE_DIR, 'raw_done')      # archivos ya procesados
CHUNKS_DIR = os.path.join(BASE_DIR, 'preprocessed')    # chunks pendientes de revisión y etiquetado
URLS_FILE = os.environ.get('URLS_FILE', os.path.join(SCRIPT_DIR, 'urls.txt'))
COOKIES_FILE = os.environ.get('YTDLP_COOKIES')

# --- Segmentación en chunks ---
MIN_CHUNK_MS = 8 * 1000        # duración mínima de un chunk; coincide con la ventana de 8 s del modelo
MAX_CHUNK_MS = 16 * 1000       # duración máxima: si no aparece una pausa antes, se corta aquí
SILENCE_GAP_MS = 400           # silencio continuo que se considera pausa natural para cortar

# --- Recorte de silencios largos ---
MIN_SILENCE_LEN_MS = 640       # un silencio más largo que esto se recorta
SILENCE_THRESH_OFFSET_DB = 16  # umbral de silencio: dBFS medio del audio menos este valor
KEEP_SILENCE_MS = 250          # margen que se conserva a cada lado de un tramo con voz

EXTENSIONES_ENTRADA = ('.wav', '.mp3', '.m4a', '.mp4', '.mov', '.mkv')


def ensure_dir(path: str):
    """Crea la carpeta y sus padres; exist_ok=True evita error si ya existe."""
    os.makedirs(path, exist_ok=True)


def trim_long_silences(audio_segment: AudioSegment,
                       min_silence_len: int = MIN_SILENCE_LEN_MS,
                       silence_thresh_offset_db: int = SILENCE_THRESH_OFFSET_DB,
                       keep_silence: int = KEEP_SILENCE_MS) -> AudioSegment:
    """Elimina los silencios mayores a min_silence_len y conserva las pausas cortas.

    El umbral de silencio es relativo al nivel medio del audio (dBFS − silence_thresh_offset_db),
    de modo que funciona igual con grabaciones de distinto volumen. Cada tramo con voz se conserva
    con keep_silence ms de margen a cada lado para no cortar el inicio ni el final de las palabras.
    """
    if len(audio_segment) == 0 or audio_segment.dBFS == float('-inf'):
        return audio_segment                       # audio vacío o completamente mudo

    silence_thresh = audio_segment.dBFS - silence_thresh_offset_db
    # detect_nonsilent devuelve [inicio, fin] en ms de cada tramo por encima del umbral.
    nonsilent_ranges = detect_nonsilent(audio_segment, min_silence_len=min_silence_len,
                                        silence_thresh=silence_thresh)
    if not nonsilent_ranges:
        return audio_segment

    output = AudioSegment.empty()
    for start, end in nonsilent_ranges:
        start = max(0, start - keep_silence)
        end = min(len(audio_segment), end + keep_silence)
        output += audio_segment[start:end]
    return output


def smart_chunking_vad(audio_segment: AudioSegment, min_chunk_ms: int, max_chunk_ms: int,
                       silence_gap_ms: int) -> list:
    """Divide el audio en chunks cortando en pausas naturales detectadas con WebRTC VAD.

    Recorre el audio en tramas de VAD_FRAME_MS y acumula tramas en el chunk actual. El chunk se
    cierra cuando ya alcanzó min_chunk_ms y hay silence_gap_ms de silencio continuo, o cuando llega
    a max_chunk_ms sin encontrar una pausa. El remanente final se conserva si supera la mitad del
    mínimo; process_and_chunk descarta después los chunks menores a MIN_CHUNK_MS.
    """
    vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
    pcm_data = audiosegment_to_pcm16(audio_segment)
    frame_size = int(TARGET_RATE * VAD_FRAME_MS / 1000) * 2      # bytes por trama (2 bytes por muestra)
    frames_needed_for_silence = silence_gap_ms // VAD_FRAME_MS
    min_bytes = (min_chunk_ms * TARGET_RATE * 2) // 1000
    max_bytes = (max_chunk_ms * TARGET_RATE * 2) // 1000

    def a_segmento(datos):
        """Convierte bytes PCM de 16 bits en un AudioSegment mono a TARGET_RATE."""
        return AudioSegment(data=bytes(datos), sample_width=2, frame_rate=TARGET_RATE, channels=1)

    chunks = []
    current_chunk_frames = bytearray()
    consecutive_silence_frames = 0

    for i in range(0, len(pcm_data), frame_size):
        frame = pcm_data[i:i + frame_size]
        if len(frame) < frame_size:                # trama incompleta al final: se agrega y se termina
            current_chunk_frames.extend(frame)
            break

        current_chunk_frames.extend(frame)
        if vad.is_speech(frame, TARGET_RATE):
            consecutive_silence_frames = 0
        else:
            consecutive_silence_frames += 1

        current_len = len(current_chunk_frames)
        pausa_tras_minimo = current_len >= min_bytes and consecutive_silence_frames >= frames_needed_for_silence
        if pausa_tras_minimo or current_len >= max_bytes:
            chunks.append(a_segmento(current_chunk_frames))
            current_chunk_frames = bytearray()
            consecutive_silence_frames = 0

    if len(current_chunk_frames) > min_bytes // 2:
        chunks.append(a_segmento(current_chunk_frames))
    return chunks


def leer_urls(ruta: str) -> list:
    """Lee las URLs de un archivo de texto: una por línea; ignora líneas vacías y las que empiezan con #.

    encoding='utf-8-sig' elimina la marca BOM que agregan algunos editores en Windows.
    """
    with open(ruta, 'r', encoding='utf-8-sig') as f:
        lineas = [linea.strip() for linea in f]
    return [linea for linea in lineas if linea and not linea.startswith('#')]


def download_audios():
    """Descarga el audio de cada URL de URLS_FILE en RAW_DIR con yt-dlp.

    Si no existe URLS_FILE, no descarga nada y solo se procesan los archivos que ya estén en RAW_DIR.
    """
    ensure_dir(RAW_DIR)
    if not os.path.exists(URLS_FILE):
        print(f'No se encontró {URLS_FILE}. Solo se procesarán los archivos locales de {RAW_DIR}.')
        return

    urls = leer_urls(URLS_FILE)
    if not urls:
        print(f'No hay URLs válidas en {URLS_FILE}.')
        return

    yt_dlp_path = shutil.which('yt-dlp')           # ruta del ejecutable en el PATH, o None
    if yt_dlp_path is None:
        print("No se encontró 'yt-dlp' en el PATH. Instálalo con: pip install yt-dlp")
        return

    for url in urls:
        print(f'\nDescargando: {url}')
        comando = [
            yt_dlp_path,
            '-x',                                  # extrae solo el audio (requiere ffmpeg)
            '--audio-format', 'wav',
            '--prefer-free-formats',               # con calidad equivalente, prefiere formatos abiertos
            '--remote-components', 'ejs:github',   # permite descargar el componente que resuelve los retos JavaScript de YouTube
            '-o', os.path.join(RAW_DIR, '%(id)s.%(ext)s'),   # nombre = identificador del video, sin título
        ]
        if COOKIES_FILE:
            comando += ['--cookies', COOKIES_FILE]  # sesión del navegador, para contenido que la exige
        comando.append(url)

        # check=False: un fallo en una URL no detiene el resto; se revisa el código de salida.
        result = subprocess.run(comando, check=False)
        if result.returncode != 0:
            print(f'Falló la descarga de {url} (código de salida {result.returncode})')
        else:
            print(f'Descarga terminada: {url}')


def convert_to_wav_if_needed(path: str) -> str:
    """Devuelve una ruta a un WAV: el mismo archivo si ya lo es, o una conversión mono a TARGET_RATE.

    ffmpeg: -y sobrescribe sin preguntar; -ac 1 mezcla a un canal; -ar fija la frecuencia de muestreo.
    """
    if os.path.splitext(path)[1].lower() == '.wav':
        return path

    ffmpeg_path = shutil.which('ffmpeg')
    if ffmpeg_path is None:
        raise RuntimeError('No se encontró ffmpeg en el PATH.')

    new_path = os.path.splitext(path)[0] + '_conv.wav'
    print(f'Convirtiendo {path} → {new_path}')
    result = subprocess.run([ffmpeg_path, '-y', '-i', path, '-ac', '1', '-ar', str(TARGET_RATE), new_path],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if result.returncode != 0 or not os.path.exists(new_path):
        raise RuntimeError(f'No se pudo convertir a WAV: {path}')
    return new_path


def process_and_chunk(country_code: str, accent_code: str):
    """Preprocesa cada archivo de RAW_DIR y guarda sus chunks válidos en CHUNKS_DIR.

    Un chunk se guarda si dura al menos MIN_CHUNK_MS y su proporción de voz es al menos
    MIN_SPEECH_RATIO. Cada archivo procesado se mueve a RAW_DONE_DIR para no procesarlo dos veces.
    """
    ensure_dir(CHUNKS_DIR)
    ensure_dir(RAW_DONE_DIR)

    all_files = [f for f in os.listdir(RAW_DIR) if f.lower().endswith(EXTENSIONES_ENTRADA)]
    if not all_files:
        print(f'No se encontraron archivos de audio o video en {RAW_DIR}.')
        return

    print(f'\nPreprocesamiento: {PREPROCESS_VERSION}')
    print(f'   país = {country_code} | acento = {accent_code} | archivos = {len(all_files)}')
    print(f'   recorte de silencios: > {MIN_SILENCE_LEN_MS} ms, umbral −{SILENCE_THRESH_OFFSET_DB} dB, '
          f'margen {KEEP_SILENCE_MS} ms')
    print(f'   chunks: {MIN_CHUNK_MS / 1000:.0f}–{MAX_CHUNK_MS / 1000:.0f} s | '
          f'proporción de voz mínima = {MIN_SPEECH_RATIO}')

    for file in all_files:
        print(f'\nProcesando: {file}')
        original_path = os.path.join(RAW_DIR, file)
        temp_converted_path = None

        try:
            path_in = convert_to_wav_if_needed(original_path)
            if path_in != original_path:
                temp_converted_path = path_in

            audio = AudioSegment.from_file(path_in).set_frame_rate(TARGET_RATE).set_channels(1)
            original_duration_ms = len(audio)

            audio = effects.normalize(audio)        # normalización de pico: el máximo queda cerca de 0 dBFS
            audio = trim_long_silences(audio)
            print(f'   Duración original: {original_duration_ms / 1000:.1f} s | '
                  f'tras recorte: {len(audio) / 1000:.1f} s')

            n_saved = 0
            if len(audio) < MIN_CHUNK_MS:
                print('   Muy corto tras el recorte de silencios; se omite.')
            else:
                chunks = smart_chunking_vad(audio, MIN_CHUNK_MS, MAX_CHUNK_MS, SILENCE_GAP_MS)
                for idx, chunk in enumerate(chunks):
                    if len(chunk) < MIN_CHUNK_MS:
                        print(f'   Chunk {idx} omitido por duración: {len(chunk) / 1000:.1f} s')
                        continue
                    speech_ratio = compute_speech_ratio(chunk)
                    if speech_ratio < MIN_SPEECH_RATIO:
                        print(f'   Chunk {idx} omitido por proporción de voz: {speech_ratio:.3f}')
                        continue

                    # Identificador aleatorio de 8 caracteres: evita colisiones entre archivos y no
                    # guarda ningún dato del origen.
                    uid = uuid.uuid4().hex[:8]
                    filename = build_chunk_filename(country_code, accent_code, uid, n_saved)
                    chunk.export(os.path.join(CHUNKS_DIR, filename), format='wav')
                    print(f'   Guardado: {filename} ({len(chunk) / 1000:.1f} s, voz {speech_ratio:.3f})')
                    n_saved += 1

            shutil.move(original_path, os.path.join(RAW_DONE_DIR, file))
            print(f'   Chunks guardados: {n_saved}')

        except Exception as e:
            print(f'   Error procesando {file}: {e}')

        finally:
            if temp_converted_path and os.path.exists(temp_converted_path):
                os.remove(temp_converted_path)


if __name__ == '__main__':
    print('=== Fase 1: preprocesamiento del corpus ===')
    for carpeta in (BASE_DIR, RAW_DIR, RAW_DONE_DIR, CHUNKS_DIR):
        ensure_dir(carpeta)

    download_audios()

    # País y acento solo se usan para nombrar los archivos; el resto de las etiquetas se asigna en la fase 2.
    print('\nCódigos para nombrar los chunks de este lote:')
    country_input = input('País (código ISO alfa-3, p. ej. MEX): ').strip()
    accent_input = input('Acento (código, p. ej. MSE): ').strip()
    try:
        country_code, accent_code = resolve_country_accent(country_input, accent_input)
    except CodigoInvalidoError as e:
        print(f'Error: {e}')
        raise SystemExit(1)

    process_and_chunk(country_code, accent_code)
    print(f'\nPreprocesamiento terminado. Revisa {CHUNKS_DIR}, elimina los chunks que no sirvan '
          'y después ejecuta label_and_finalize.py.')