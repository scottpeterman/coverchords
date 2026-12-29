# coverchords

Builds lyrics and chords for learning cover songs.

Upload a song and get a practice page: chords over the lyrics, following along as it plays. Runs on the ThinkStation's GPU, with nothing sent outside once the models have downloaded.

For each song it:

1. splits the recording into vocals, bass, drums and everything else (Demucs)
2. finds the key, tempo and chords (from coverchords)
3. transcribes the vocals with word timing (Whisper large-v3, from sermonlib)

## Setup

Needs Docker with the NVIDIA container toolkit, as sermonlib does.

```
cp .env.example .env
docker compose build
docker compose up -d
```

The containers are named `coverlib-web` and `coverlib-worker`. Open `http://<thinkstation>:8096`. The first song also downloads the Demucs and Whisper models into `./data/models`.

There is no login, so keep it on your home network.

### Without Docker (CPU)

For trying it on a laptop. Needs ffmpeg and Python 3.13 or later. The other requirements files are pinned for the container and won't install here.

```
python3 -m venv venv && . venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-local.txt
./run-local.sh
```

Open `http://localhost:8096`. Expect a song to take a few times its own length, and about 4 GB of memory while it transcribes.

## Learning a song

- **Paste your own lyrics** under **Lyrics**. A whole chord sheet is fine: chord lines and capo notes are skipped, `[SECTION]` names are kept. Your words stay as written and only the timing comes from the recording. Verses that aren't in the recording are shown grey.
- **Capo and tuning** are ranked with the easiest shapes first. Your choice is remembered for each song.
- **What you hear:** full song, no vocals, no guitar/keys (play that part yourself), or vocals, guitar/keys or bass alone.
- **Speed** slows the song without changing pitch. **Loop** repeats the lines or bars you tap.
- A faded chord is one still ringing from the line before.
- **Show bars**, then **Fix chords**, corrects a chord. Fixes are kept if you find the chords again.
- **Export chord sheet** copies or downloads the result as plain text with chords above the lyrics, or as ChordPro. Both paste straight into CouchGuitar; set its Format to match.

If the count feels wrong, open **Timing and detection**: change the tempo to half speed, or move the bar lines by a beat. That reruns only the chords.

## Design

```mermaid
flowchart TB
    browser["Browser<br/>phone, tablet or laptop"]

    subgraph web["coverlib-web container (CPU)"]
        webpy["web.py<br/>pages, API, upload, audio"]
        sheet["sheet.py<br/>times your lyrics to the singing,<br/>puts chords over words"]
    end

    subgraph data["./data (shared volume)"]
        sqlite[("songs.db<br/>queue, results, your edits")]
        files[("songs/ID/<br/>original, stems, mixes")]
        models[("models/<br/>Demucs and Whisper")]
    end

    subgraph worker["coverlib-worker container (GPU)"]
        workerpy["worker.py<br/>runs one step at a time"]
        s1["1 Stems<br/>demucs, then practice mixes"]
        s2["2 Chords, CPU only<br/>chord_step.py, chords.py"]
        s3["3 Lyrics<br/>lyrics.py"]
    end

    subgraph deps["Direct dependencies"]
        flask["flask, waitress"]
        ffmpeg["ffmpeg, ffprobe"]
        torch["demucs, torch, numpy<br/>own venv: /opt/stems"]
        librosa["librosa, numpy"]
        whisper["faster-whisper, numpy<br/>CUDA 12 cuBLAS and cuDNN"]
    end

    browser <-->|"HTTP 8096"| webpy
    webpy --> sheet
    webpy <--> sqlite
    webpy <--> files
    sqlite <-->|"polls queue, saves results"| workerpy
    workerpy --> s1 --> s2 --> s3
    files <-->|"every step reads and writes"| workerpy
    s1 -.-> models
    s3 -.-> models

    webpy -.- flask
    webpy -.- ffmpeg
    s1 -.- torch
    s1 -.- ffmpeg
    s2 -.- librosa
    s2 -.- ffmpeg
    s3 -.- whisper
    s3 -.- ffmpeg

    classDef dep fill:#eef1f5,stroke:#8a94a3,color:#1f2933
    class flask,ffmpeg,torch,librosa,whisper dep
```

- **Web and worker never call each other.** They share the database, so either can restart without losing the queue.
- **Each step is its own process.** Its GPU memory is freed when it exits, and Stop can end it partway through.
- **Demucs has its own Python environment** because PyTorch and Whisper's CTranslate2 bring different versions of cuDNN.
- **Your lyrics and chord fixes are stored apart from the detected results**, so running a step again never overwrites them.

The diagram shows only packages the code uses directly. The requirements files pin everything those packages pull in as well. The tests also use soundfile.

## Where things live

```
data/songs.db           library, lyrics, chord fixes
data/songs/<id>/        original file, stems, practice mixes (about 20 MB per minute of music)
data/models/            Demucs and Whisper models (can be downloaded again)
```

Back up `data/songs.db` and `data/songs/`.

## Settings (.env, then `docker compose up -d worker`)

| setting | default | |
|---|---|---|
| `WEB_PORT` | 8096 | needs `docker compose up -d` |
| `COMPUTE_TYPE` | float16 | `int8_float16` uses less GPU memory |
| `WHISPER_MODEL` | large-v3 | |
| `SONG_LANGUAGE` | en | empty detects it per song |

If a step fails for lack of GPU memory, unload the Ollama model and press **Try again**. Finished steps aren't repeated.

Logs: `docker logs -f coverlib-worker`
