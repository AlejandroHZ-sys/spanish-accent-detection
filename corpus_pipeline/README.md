# Corpus pipeline

Scripts used to collect and label the speech corpus. They work as a template: they download or take local audio, cut it into clean speech chunks, and register each chunk with its labels in a metadata file. No audio or metadata is included in this repository (see [`data/README.md`](../data/README.md)).

| Script | Role |
|---|---|
| `audio_utils.py` | Shared configuration (sample rate, VAD settings), speech ratio, accent/country catalog and file naming. Imported by the other two scripts. |
| `preprocess_audio.py` | Phase 1: download, convert, normalize, trim silences, cut into chunks and filter them. |
| `label_and_finalize.py` | Phase 2: label a reviewed batch, move it to its final folder and append it to `metadata.csv`. |

## Workflow

```
urls.txt / corpus/raw/
        │
        ▼
preprocess_audio.py ──▶ corpus/preprocessed/ ──▶ manual review ──▶ label_and_finalize.py ──▶ corpus/chunks/COUNTRY/ACCENT/
                                                 (delete bad chunks)                          corpus/metadata.csv
```

1. **Collect.** Write the URLs of one speaker in `urls.txt`, or place local audio or video files in `corpus/raw/`.
2. **Phase 1.** Run `python preprocess_audio.py` and enter the country and accent codes of the batch. For each input file the script:
   - converts it to WAV, 16 kHz, mono;
   - normalizes its peak level;
   - removes silences longer than 640 ms, keeping 250 ms around each speech segment;
   - cuts it into chunks of 8 to 16 s, ending each chunk at a natural pause;
   - keeps only chunks of at least 8 s with a speech ratio of at least 0.85;
   - saves them as `COUNTRY_ACCENT_<id>_c<n>.wav` and moves the input file to `corpus/raw_done/`.
3. **Review.** Listen to the chunks in `corpus/preprocessed/` and delete those with another speaker, music, a different language or audio that does not represent the accent.
4. **Phase 2.** Run `python label_and_finalize.py` and enter the speaker labels. Each chunk is moved to `corpus/chunks/COUNTRY/ACCENT/` and gets one row in `corpus/metadata.csv`.
5. Clear `urls.txt` before starting the next speaker.

A batch must contain a single speaker. Phase 2 asks for the labels once and applies them to every chunk in `corpus/preprocessed/`, so mixing speakers in one batch would assign wrong labels without any error.

## Setup

Requirements: Python 3.10 or later and [ffmpeg](https://ffmpeg.org/) available in the `PATH`.

```bash
pip install yt-dlp pydub webrtcvad-wheels numpy pandas
```

`webrtcvad-wheels` provides the `webrtcvad` module with prebuilt binaries, so it installs on Windows without a C compiler. Recent versions of yt-dlp may need a JavaScript runtime to download from YouTube; see the yt-dlp documentation if downloads fail.

### Configuration

Paths are read from environment variables, so the scripts can run from any folder:

| Variable | Default | Content |
|---|---|---|
| `CORPUS_DIR` | `corpus/` next to the scripts | Working folder: `raw/`, `raw_done/`, `preprocessed/`, `chunks/`, `metadata.csv` |
| `URLS_FILE` | `urls.txt` next to the scripts | URLs to download, one per line; empty lines and lines starting with `#` are ignored |
| `YTDLP_COOKIES` | not set | Cookies file for yt-dlp (optional) |

**`urls.txt`** holds the source URLs of the current batch, all from the same speaker. Phase 1 downloads them, and phase 2 stores them in the `url` column so that every chunk can be traced back to its source.

**Cookies** are only needed for content that requires a signed-in session, such as age-restricted videos. The file is a browser session exported in Netscape format, so it gives access to your account: keep it outside the repository. The root `.gitignore` excludes `cookies*.txt` and `urls.txt`.

Processing parameters are constants at the top of each script and can be changed for other datasets:

| Parameter | File | Default |
|---|---|---|
| `MIN_CHUNK_MS`, `MAX_CHUNK_MS` | `preprocess_audio.py` | 8 s and 16 s |
| `SILENCE_GAP_MS` | `preprocess_audio.py` | 400 ms of silence to end a chunk |
| `MIN_SILENCE_LEN_MS`, `SILENCE_THRESH_OFFSET_DB`, `KEEP_SILENCE_MS` | `preprocess_audio.py` | 640 ms, 16 dB below the mean level, 250 ms |
| `TARGET_RATE` | `audio_utils.py` | 16 kHz |
| `VAD_AGGRESSIVENESS` | `audio_utils.py` | 2 (scale 0–3) |
| `MIN_SPEECH_RATIO` | `audio_utils.py` | 0.85 |

The chunk length is the main choice to adapt: longer chunks keep more prosodic context per sample, while shorter ones produce more samples and match fixed-length model inputs.

## Output

`metadata.csv` has one row per chunk:

| Column | Values |
|---|---|
| `filename` | `COUNTRY_ACCENT_<id>_c<n>.wav` |
| `country`, `accent` | ISO 3166-1 alpha-3 country code and accent code (21 countries, 58 accents), read from the file name |
| `speaker_id` | `SPKnnn`, numbered within each accent |
| `source` | `YT` YouTube, `TT` TikTok, `IG` Instagram/Reels, `FB` Facebook Videos, `RG` Radio Garden, `LOC` local file, `TG` Telegram, `TW` X/Twitter, `MIC` own recording, `TV` online news/TV, `WEB` generic website |
| `gender` | `M`, `F`, `U` (unknown) |
| `noise_level` | `LOW`, `MED`, `HIG` (perceived background noise) |
| `device_type` | `MBL` mobile, `PRO` professional studio, `CMB` computer/laptop, `ENV` environmental device, `UNK` unknown |
| `duration_s`, `speech_ratio` | Chunk duration in seconds and fraction of 30 ms frames classified as speech |
| `url` | Source URLs of the batch |

Every label is checked against its catalog when it is entered, and the country and accent codes are checked against each other, so a typo stops the script instead of reaching the CSV. Files already present in `metadata.csv` are skipped, and each chunk is registered right after it is moved, so an interrupted run does not leave unregistered files.

The experiment notebooks read a consolidated version of this output: the chunks packed in a tar file organized by region, and a metadata file with derived columns (`region`, `ruta`, `speaker_key`, `audio_id`). That consolidation and validation step is not included; its schema is described in [`data/README.md`](../data/README.md).

## Design decisions

### Two phases with a human checkpoint

The scripts can verify format, duration and amount of speech, but they cannot confirm that a chunk contains one speaker of the stated accent. Splitting the pipeline in two phases leaves a review step between automatic processing and the final corpus, where unsuitable chunks are deleted before they receive labels.

### Audio format: WAV, 16 kHz, mono, 16-bit PCM

The model used downstream (XLS-R) was pretrained on 16 kHz audio, so this rate avoids resampling later. Mono and a single sample format remove channel and encoding differences between platforms, and PCM is lossless, so no compression is added after download.

### Silence trimming and pause-based chunking

Long silences carry no accent information and would lower the speech ratio of otherwise good chunks. The silence threshold is relative to each file's mean level, so it behaves the same on loud and quiet recordings, and a 250 ms margin keeps short pauses, which are part of the speaker's rhythm. Chunks end at a pause of at least 400 ms after the minimum length, so words are not cut in half; if no pause appears, the chunk is cut at the maximum length.

### Speech ratio filter

The speech ratio is the fraction of 30 ms frames that the VAD classifies as speech. Chunks below the threshold usually contain music, noise or long gaps. It is computed again in phase 2 on the final chunk and stored in the CSV, so it can be used later as a quality variable.

### Random file identifiers

Chunk names use the first 8 hex characters of a random UUID plus the chunk index. The identifier avoids name collisions between files of the same accent and contains no information about the source video or the speaker.

### Tool choices

| Need | Tool | Alternatives considered |
|---|---|---|
| Download | **yt-dlp** | youtube-dl is updated less often and breaks when platforms change; pytube only supports YouTube. yt-dlp is actively maintained and supports the platforms used here (YouTube, TikTok, Instagram, Facebook, among others) with a single interface. |
| Decoding and conversion | **ffmpeg** | It reads every container and codec found in the sources (MP4, MOV, MKV, M4A, MP3) and resamples in the same step. |
| Audio handling | **pydub** | A small API over ffmpeg for loading, normalizing, slicing and detecting silence, enough for this task without a heavier signal-processing library. |
| Voice activity detection | **WebRTC VAD** | Silero VAD and pyannote are neural models and more accurate under noise or music, but need PyTorch and model downloads, and pyannote targets segmentation and diarization rather than frame-level filtering. WebRTC VAD runs on CPU, is deterministic, works on 10–30 ms frames and has no model to download. For filtering chunks and measuring their speech ratio, that accuracy was enough, and the human review covers its errors. |

### Approaches tested and not adopted

| Approach | Goal | Reason it was not adopted |
|---|---|---|
| Speaker diarization | Split long multi-speaker audio (podcasts, interviews) by speaker automatically | It fragmented turns, confused speakers with similar voices and produced segments with overlapping speech, putting the single-speaker condition of each sample at risk |
| Source separation with Demucs | Remove music and background noise before chunking | In some cases it added artifacts or altered the voice, which can affect the phonetic and prosodic cues used to identify the accent |
| Fully automatic processing of long audio | Collect from long content without full review | It saved review time but increased the risk of badly segmented, multi-speaker or mislabeled samples |

## Limitations

- The pipeline does not check that the accent label is correct; that depends on the source selection and the manual review.
- Labels are entered once per batch, so a batch with more than one speaker produces wrong metadata.
- WebRTC VAD can classify singing, some music or crowd noise as speech, so the speech ratio is an approximate measure.
- No transcription or content analysis is performed: the pipeline only works on acoustic properties, file organization and metadata.

## Responsible use

The scripts download publicly available content. Anyone using them is responsible for respecting the terms of service of each platform and the rights of the people recorded. The corpus built with these scripts is used for research and is not redistributed.