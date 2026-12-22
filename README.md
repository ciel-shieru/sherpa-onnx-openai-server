# sherpa-onnx-openai-server

Small Rust HTTP service that exposes OpenAI-compatible text-to-speech and speech-to-text endpoints backed by `sherpa-onnx`: Kokoro `OfflineTts` for TTS and Qwen3-ASR `OfflineRecognizer` for ASR.

## API

- `GET /healthz`
- `GET /v1/models`
- `POST /v1/audio/speech`
- `POST /v1/audio/transcriptions` (enabled when `ASR_MODEL_DIR` is set)

`POST /v1/audio/speech` uses `async-openai` request types for the OpenAI speech schema. This service supports string voices mapped to Kokoro speaker ids and these output formats:

- `mp3` default, encoded with `ffmpeg`
- `wav`
- `pcm` little-endian signed 16-bit mono PCM
- `flac`, encoded with `ffmpeg`

`opus`, `aac`, custom voice objects, streaming, custom voice creation, and `/v1/audio/voices` are not implemented.

## ASR (speech-to-text)

`POST /v1/audio/transcriptions` accepts `multipart/form-data` with a required `file` field (any audio `ffmpeg` can decode), a required `model` field matched against the ASR model aliases, and optional `language` and `response_format` fields. Audio is resampled to mono 16 kHz f32 with `ffmpeg` before recognition. Uploads are capped at 25 MiB.

- `response_format: json` (default) returns `{"text": "..."}`.
- `response_format: text` returns the transcript as `text/plain`.
- `verbose_json`, `srt`, and `vtt` are rejected with `invalid_request_error`: sherpa-onnx emits no timestamps on this path.
- `temperature`, `timestamp_granularities`, and similar OpenAI fields are accepted and ignored.
- `language` is accepted and ignored: the sherpa-onnx 2.0.4 Qwen3-ASR bindings expose no language knob, and inventing semantics for it would be misleading.

The ASR engine is a Qwen3-ASR offline recognizer (`conv_frontend` + `encoder` + `decoder` ONNX models plus a tokenizer directory). Expected layout under `ASR_MODEL_DIR`:

```text
ASR_MODEL_DIR
  conv_frontend.onnx
  encoder.onnx
  decoder.onnx
  tokenizer
```

Enable ASR by setting `ASR_MODEL_DIR`; without it the server stays TTS-only, exactly as before this feature existed. `MOCK_ASR=true` serves canned transcripts without any model files, mirroring `MOCK_TTS=true`.

## Recommended Model

For this service, use `kokoro-multi-lang-v1_1` from the official k2-fsa `sherpa-onnx` TTS model release. It is the newer Kokoro Chinese + English package, has 103 speakers, and is listed by the sherpa-onnx Kokoro documentation as both normal precision and int8 variants:

- `kokoro-multi-lang-v1_1.tar.bz2`
- `kokoro-int8-multi-lang-v1_1.tar.bz2`

Use the normal precision package for the `:cuda` image unless image/disk size is the priority. Use the int8 package for the `:cpu` image or smaller deployments.

Download the CUDA/default model:

```powershell
mkdir D:\models
curl.exe -L https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2 -o D:\models\kokoro-multi-lang-v1_1.tar.bz2
tar -xf D:\models\kokoro-multi-lang-v1_1.tar.bz2 -C D:\models
```

Download the smaller int8 model for CPU deployments:

```powershell
mkdir D:\models
curl.exe -L https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-multi-lang-v1_1.tar.bz2 -o D:\models\kokoro-int8-multi-lang-v1_1.tar.bz2
tar -xf D:\models\kokoro-int8-multi-lang-v1_1.tar.bz2 -C D:\models
```

Expected layout after extraction:

```text
D:\models
  kokoro-multi-lang-v1_1
    model.onnx
    voices.bin
    tokens.txt
    espeak-ng-data
    lexicon-us-en.txt
    lexicon-zh.txt
    dict
  kokoro-int8-multi-lang-v1_1
    model.onnx
    voices.bin
    tokens.txt
    espeak-ng-data
```

The older `kokoro-multi-lang-v1_0` is also supported and documented by k2-fsa. It has fewer speakers, but the same simple layout: `model.onnx`, `voices.bin`, `tokens.txt`, and `espeak-ng-data`.

The local and GitHub Actions smoke tests use `MOCK_TTS=true` and `MOCK_ASR=true` because CI does not mount real models. That verifies the HTTP API, GHCR image startup, and the audio encode/decode paths; it does not prove a real Kokoro or Qwen3-ASR model can run on your GPU. Use the Docker run command below for real-model verification.

References:

- https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kokoro.html
- https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models

## Configuration

Recommended:

- `MODEL_DIR`, the mounted model root
- `MODEL_NAME`, optional subdirectory under `MODEL_DIR`

With `MODEL_DIR=/models` and `MODEL_NAME=kokoro-multi-lang-v1_1`, the service looks for:

- `/models/kokoro-multi-lang-v1_1/model.onnx`
- `/models/kokoro-multi-lang-v1_1/voices.bin`
- `/models/kokoro-multi-lang-v1_1/tokens.txt`
- `/models/kokoro-multi-lang-v1_1/espeak-ng-data`
- `/models/kokoro-multi-lang-v1_1/lexicon-us-en.txt`, if present
- `/models/kokoro-multi-lang-v1_1/lexicon-zh.txt`, if present
- `/models/kokoro-multi-lang-v1_1/dict`, if present

Advanced overrides:

- `KOKORO_MODEL`
- `KOKORO_VOICES`
- `KOKORO_TOKENS`
- `KOKORO_DATA_DIR`

Optional:

- `KOKORO_MODEL_FILE`, default `model.onnx`
- `KOKORO_VOICES_FILE`, default `voices.bin`
- `KOKORO_TOKENS_FILE`, default `tokens.txt`
- `KOKORO_DATA_DIR_NAME`, default `espeak-ng-data`, with `data/espeak-ng-data` also detected
- `KOKORO_LEXICON`, comma-separated paths; inferred from `lexicon-us-en.txt,lexicon-zh.txt` if present
- `KOKORO_DICT_DIR`, inferred from `dict` if present
- `KOKORO_LANG`
- `VOICE_MAP_JSON`, for example `{"alloy":0,"nova":4}`
- `MODEL_ALIASES`, comma-separated. Default: `tts-1,tts-1-hd,gpt-4o-mini-tts`
- `ASR_MODEL_DIR`, enables ASR when set; see the ASR section above
- `ASR_CONV_FRONTEND`, default `conv_frontend.onnx` resolved against `ASR_MODEL_DIR`
- `ASR_ENCODER`, default `encoder.onnx` resolved against `ASR_MODEL_DIR`
- `ASR_DECODER`, default `decoder.onnx` resolved against `ASR_MODEL_DIR`
- `ASR_TOKENIZER`, default `tokenizer` resolved against `ASR_MODEL_DIR`
- `ASR_MAX_TOTAL_LEN`, default `4096` (the sherpa-onnx default of 512 truncates long turns)
- `ASR_MAX_NEW_TOKENS`, default `1024` (the sherpa-onnx default of 128)
- `ASR_MODEL_ALIASES`, comma-separated. Default: `qwen3-asr-1.7b,qwen3-asr`
- `OPENAI_API_KEY`, enables Bearer auth when set
- `BIND_ADDR`, default `0.0.0.0:8080`
- `MAX_CONCURRENT_SYNTHESIS`, default `1`; legacy TTS-only concurrency knob
- `MAX_CONCURRENT_INFERENCE`, defaults to `MAX_CONCURRENT_SYNTHESIS` when unset; shared inference budget for TTS and ASR
- `MOCK_TTS` / `MOCK_ASR`, set to `true` to serve canned responses without model files
- `SHERPA_ONNX_PROVIDER`, default `cuda`
- `SHERPA_ONNX_NUM_THREADS`, default `1`
- `SHERPA_ONNX_DEBUG`, default `false`

Default voice ids:

| Voice | Speaker id |
| --- | ---: |
| `alloy` | 0 |
| `echo` | 1 |
| `fable` | 2 |
| `onyx` | 3 |
| `nova` | 4 |
| `shimmer` | 5 |

## Docker

The Dockerfile and CI pipeline for this fork live in a separate repository:
https://github.com/ciel-shieru/sherpa-onnx-openai-server-image

It publishes `ghcr.io/ciel-shieru/sherpa-onnx-openai-server-image:cuda`, built from this repository at a pinned commit against the official sherpa-onnx v2.0.4 CUDA prebuilt libraries (sha256-verified in the build).

Note: the CI of this repository no longer publishes images. It runs the test suite and build-only Docker builds for both variants; publishing moved to the image pipeline repository above.

Images:

- `:cpu` is built with this crate's `native-shared` feature and links the official sherpa-onnx Linux x64 shared CPU prebuilt libraries.
- `:cuda` is built with this crate's `native-shared` feature, links the official sherpa-onnx CUDA 12.x + cuDNN 9.x shared GPU prebuilt libraries, and runs on `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04`.

If the CUDA image logs `Available providers: CPUExecutionProvider`, it is not using a GPU-enabled sherpa-onnx native library. Rebuild or pull a newer `:cuda` image. A CUDA base image alone is not sufficient; the Rust binary must be linked against the GPU sherpa-onnx libraries.

Run with a mounted Kokoro model directory (and optionally a Qwen3-ASR directory):

```powershell
docker run --rm --gpus all -p 8080:8080 `
  -v D:\models:/models:ro `
  -e MODEL_DIR=/models `
  -e MODEL_NAME=kokoro-multi-lang-v1_1 `
  ghcr.io/ciel-shieru/sherpa-onnx-openai-server-image:cuda
```

## Development

```powershell
cargo test
```
