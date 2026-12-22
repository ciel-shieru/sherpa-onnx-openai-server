use crate::{
    asr::Transcriber,
    audio::{
        decode_audio_to_f32_16k_mono, encode_audio, format_name, SpeechResponseFormatExt,
        MAX_UPLOAD_BYTES,
    },
    error::ApiError,
    tts::SpeechSynthesizer,
};
use async_openai::types::audio::{CreateSpeechRequest, SpeechModel, SpeechResponseFormat, Voice};
use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Multipart, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Serialize;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};
use tracing::info;

const MAX_INPUT_CHARS: usize = 4096;

#[derive(Clone)]
pub struct AppState {
    pub synthesizer: Arc<dyn SpeechSynthesizer>,
    pub transcriber: Option<Arc<dyn Transcriber>>,
    pub model_aliases: Arc<HashSet<String>>,
    pub model_list: Arc<Vec<String>>,
    pub asr_model_list: Arc<Vec<String>>,
    pub asr_aliases: Arc<HashSet<String>>,
    pub voice_map: Arc<HashMap<String, i32>>,
    pub api_key: Option<Arc<String>>,
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/models", get(list_models))
        .route("/v1/audio/speech", post(create_speech))
        .route(
            "/v1/audio/transcriptions",
            post(create_transcription).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .with_state(state)
}

pub fn state_from_parts(
    synthesizer: Arc<dyn SpeechSynthesizer>,
    model_aliases: Vec<String>,
    voice_map: HashMap<String, i32>,
    api_key: Option<String>,
    transcriber: Option<Arc<dyn Transcriber>>,
    asr_aliases: Vec<String>,
) -> AppState {
    AppState {
        synthesizer,
        transcriber,
        model_aliases: Arc::new(model_aliases.iter().cloned().collect()),
        model_list: Arc::new(model_aliases),
        asr_model_list: Arc::new(asr_aliases.clone()),
        asr_aliases: Arc::new(asr_aliases.iter().cloned().collect()),
        voice_map: Arc::new(
            voice_map
                .into_iter()
                .map(|(k, v)| (k.to_lowercase(), v))
                .collect(),
        ),
        api_key: api_key.map(Arc::new),
    }
}

async fn healthz() -> &'static str {
    "ok"
}

async fn list_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<ModelList>, ApiError> {
    authorize(&state, &headers)?;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default();
    let data = state
        .model_list
        .iter()
        .chain(state.asr_model_list.iter())
        .map(|id| Model {
            id: id.clone(),
            object: "model",
            created,
            owned_by: "local",
        })
        .collect();
    Ok(Json(ModelList {
        object: "list",
        data,
    }))
}

async fn create_speech(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<CreateSpeechRequest>,
) -> Result<Response, ApiError> {
    authorize(&state, &headers)?;
    let normalized = validate_request(request, &state)?;
    let audio = state
        .synthesizer
        .synthesize(normalized.input, normalized.speaker_id, normalized.speed)
        .await
        .map_err(|err| ApiError::internal(err.to_string()))?;
    let bytes = encode_audio(&audio, normalized.response_format)
        .map_err(|err| ApiError::internal(err.to_string()))?;

    Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            normalized.response_format.content_type(),
        )
        .body(Body::from(bytes))
        .map_err(|err| ApiError::internal(err.to_string()))
}

async fn create_transcription(
    State(state): State<AppState>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<Response, ApiError> {
    authorize(&state, &headers)?;

    let Some(transcriber) = state.transcriber.clone() else {
        return Err(ApiError::invalid_request(
            "ASR is not configured; set ASR_MODEL_DIR to enable /v1/audio/transcriptions",
            None,
        ));
    };

    let upload = read_transcription_multipart(&mut multipart).await?;

    let model = upload
        .model
        .ok_or_else(|| ApiError::invalid_request("model is required", "model"))?;
    if !state.asr_aliases.contains(&model) {
        return Err(ApiError::invalid_request(
            format!("Unknown model: {model}"),
            "model",
        ));
    }

    let response_format = upload.response_format.unwrap_or_else(|| "json".to_owned());
    match response_format.as_str() {
        "json" | "text" => {}
        "verbose_json" | "srt" | "vtt" => {
            return Err(ApiError::invalid_request(
                format!(
                    "Unsupported response_format: {response_format}. sherpa-onnx transcription does not emit timestamps on this path; use json or text"
                ),
                "response_format",
            ));
        }
        other => {
            return Err(ApiError::invalid_request(
                format!("Unsupported response_format: {other}"),
                "response_format",
            ));
        }
    }

    let bytes = upload
        .file
        .ok_or_else(|| ApiError::invalid_request("file is required", "file"))?;
    if bytes.is_empty() {
        return Err(ApiError::invalid_request(
            "file must not be empty",
            "file",
        ));
    }
    if bytes.len() > MAX_UPLOAD_BYTES {
        return Err(ApiError::invalid_request(
            format!("file must be at most {MAX_UPLOAD_BYTES} bytes"),
            "file",
        ));
    }
    // The `language` field is accepted but ignored: the sherpa-onnx 2.0.4
    // Qwen3-ASR bindings expose no language knob (see README), and inventing
    // semantics for it would be misleading.

    let (samples, sample_rate) =
        tokio::task::spawn_blocking(move || decode_audio_to_f32_16k_mono(&bytes))
            .await
            .map_err(|err| ApiError::internal(err.to_string()))?
            .map_err(|err| {
                ApiError::invalid_request(format!("failed to decode audio: {err}"), "file")
            })?;

    let text = transcriber
        .transcribe(&samples, sample_rate)
        .await
        .map_err(|err| ApiError::internal(err.to_string()))?;
    info!(
        model = %model,
        chars = text.chars().count(),
        "transcription request completed"
    );

    if response_format == "text" {
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/plain")
            .body(Body::from(text))
            .map_err(|err| ApiError::internal(err.to_string()))
    } else {
        Ok(Json(TranscriptionResponse { text }).into_response())
    }
}

struct TranscriptionUpload {
    file: Option<Vec<u8>>,
    model: Option<String>,
    #[allow(dead_code)]
    language: Option<String>,
    response_format: Option<String>,
}

async fn read_transcription_multipart(
    multipart: &mut Multipart,
) -> Result<TranscriptionUpload, ApiError> {
    let mut upload = TranscriptionUpload {
        file: None,
        model: None,
        language: None,
        response_format: None,
    };

    loop {
        let Some(field) = multipart
            .next_field()
            .await
            .map_err(|err| {
                ApiError::invalid_request(
                    format!("invalid multipart body: {}", err.body_text()),
                    None,
                )
            })? else {
            break;
        };

        let name = field.name().unwrap_or_default().to_owned();
        match name.as_str() {
            "file" => {
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|err| {
                        ApiError::invalid_request(
                            format!("failed to read file field: {}", err.body_text()),
                            "file",
                        )
                    })?;
                upload.file = Some(bytes.to_vec());
            }
            "model" => upload.model = Some(read_text_field(field, "model").await?),
            "language" => upload.language = Some(read_text_field(field, "language").await?),
            "response_format" => {
                upload.response_format = Some(read_text_field(field, "response_format").await?)
            }
            // OpenAI clients may send temperature, timestamp_granularities and
            // similar fields; accept and ignore them.
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    Ok(upload)
}

async fn read_text_field(
    field: axum::extract::multipart::Field<'_>,
    name: &'static str,
) -> Result<String, ApiError> {
    field
        .text()
        .await
        .map_err(|err| {
            ApiError::invalid_request(
                format!("invalid {name} field: {}", err.body_text()),
                name,
            )
        })
}

fn authorize(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(expected) = &state.api_key else {
        return Ok(());
    };

    let Some(actual) = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    else {
        return Err(ApiError::unauthorized("Missing Authorization header"));
    };
    let Some(token) = actual.strip_prefix("Bearer ") else {
        return Err(ApiError::unauthorized("Invalid Authorization header"));
    };
    if token != expected.as_str() {
        return Err(ApiError::unauthorized("Invalid API key"));
    }

    Ok(())
}

#[derive(Debug, Clone)]
struct NormalizedSpeechRequest {
    input: String,
    speaker_id: i32,
    response_format: SpeechResponseFormat,
    speed: f32,
}

fn validate_request(
    request: CreateSpeechRequest,
    state: &AppState,
) -> Result<NormalizedSpeechRequest, ApiError> {
    let model = speech_model_id(&request.model);
    if !state.model_aliases.contains(&model) {
        return Err(ApiError::invalid_request(
            format!("Unknown model: {model}"),
            "model",
        ));
    }

    let input = request.input;
    if input.is_empty() {
        return Err(ApiError::invalid_request("input is required", "input"));
    }
    if input.chars().count() > MAX_INPUT_CHARS {
        return Err(ApiError::invalid_request(
            "input must be 4096 characters or fewer",
            "input",
        ));
    }

    let voice = voice_id(&request.voice)?;
    let Some(&speaker_id) = state.voice_map.get(&voice) else {
        return Err(ApiError::invalid_request(
            format!("Unknown voice: {voice}"),
            "voice",
        ));
    };

    let speed = request.speed.unwrap_or(1.0);
    if !(0.25..=4.0).contains(&speed) {
        return Err(ApiError::invalid_request(
            "speed must be between 0.25 and 4.0",
            "speed",
        ));
    }

    let response_format = request.response_format.unwrap_or(SpeechResponseFormat::Mp3);
    if !response_format.is_supported_by_service() {
        return Err(ApiError::invalid_request(
            format!(
                "Unsupported response_format: {}",
                format_name(response_format)
            ),
            "response_format",
        ));
    }

    Ok(NormalizedSpeechRequest {
        input,
        speaker_id,
        response_format,
        speed,
    })
}

fn speech_model_id(model: &SpeechModel) -> String {
    match model {
        SpeechModel::Tts1 => "tts-1".to_owned(),
        SpeechModel::Tts1Hd => "tts-1-hd".to_owned(),
        SpeechModel::Gpt4oMiniTts => "gpt-4o-mini-tts".to_owned(),
        SpeechModel::Other(model) => model.clone(),
    }
}

fn voice_id(voice: &Voice) -> Result<String, ApiError> {
    let value = serde_json::to_value(voice).map_err(|err| ApiError::internal(err.to_string()))?;
    value
        .as_str()
        .map(|voice| voice.to_lowercase())
        .ok_or_else(|| ApiError::invalid_request("Custom voice objects are not supported", "voice"))
}

#[derive(Debug, Serialize)]
struct TranscriptionResponse {
    text: String,
}

#[derive(Debug, Serialize)]
struct ModelList {
    object: &'static str,
    data: Vec<Model>,
}

#[derive(Debug, Serialize)]
struct Model {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        asr::MockTranscriber, audio::float_pcm_to_wav, audio::SynthesizedAudio,
        config::default_voice_map,
    };
    use anyhow::Result;
    use async_trait::async_trait;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    struct FakeSynthesizer;

    #[async_trait]
    impl SpeechSynthesizer for FakeSynthesizer {
        async fn synthesize(
            &self,
            _input: String,
            _speaker_id: i32,
            _speed: f32,
        ) -> Result<SynthesizedAudio> {
            Ok(SynthesizedAudio {
                samples: vec![0.0, 0.25, -0.25],
                sample_rate: 24_000,
            })
        }
    }

    fn test_app(api_key: Option<&str>) -> Router {
        let state = state_from_parts(
            Arc::new(FakeSynthesizer),
            vec!["tts-1".to_owned(), "gpt-4o-mini-tts".to_owned()],
            default_voice_map(),
            api_key.map(str::to_owned),
            None,
            Vec::new(),
        );
        build_router(state)
    }

    fn asr_test_app(api_key: Option<&str>) -> Router {
        let state = state_from_parts(
            Arc::new(FakeSynthesizer),
            vec!["tts-1".to_owned()],
            default_voice_map(),
            api_key.map(str::to_owned),
            Some(Arc::new(MockTranscriber) as Arc<dyn Transcriber>),
            vec!["qwen3-asr-1.7b".to_owned(), "qwen3-asr".to_owned()],
        );
        build_router(state)
    }

    async fn post_speech(body: serde_json::Value) -> Response {
        test_app(None)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    const TEST_BOUNDARY: &str = "----voiceServiceTestBoundary0123456789";

    fn sample_wav() -> Vec<u8> {
        // 100 ms of silence at 16 kHz so ffmpeg has something real to decode.
        float_pcm_to_wav(&vec![0.0; 1_600], 16_000).unwrap()
    }

    fn multipart_body(file: Option<&[u8]>, fields: &[(&str, &str)]) -> Vec<u8> {
        let mut body = Vec::new();
        if let Some(bytes) = file {
            body.extend_from_slice(
                format!("--{TEST_BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes(),
            );
            body.extend_from_slice(bytes);
            body.extend_from_slice(b"\r\n");
        }
        for (name, value) in fields {
            body.extend_from_slice(
                format!("--{TEST_BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes(),
            );
        }
        body.extend_from_slice(format!("--{TEST_BOUNDARY}--\r\n").as_bytes());
        body
    }

    async fn post_transcription(app: Router, body: Vec<u8>, auth: Option<&str>) -> Response {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={TEST_BOUNDARY}"),
            );
        if let Some(key) = auth {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {key}"));
        }
        app.oneshot(builder.body(Body::from(body)).unwrap())
            .await
            .unwrap()
    }

    fn ffmpeg_available() -> bool {
        std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok()
    }

    #[tokio::test]
    async fn healthz_returns_ok() {
        let response = test_app(None)
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn models_requires_auth_when_key_is_configured() {
        let response = test_app(Some("secret"))
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        let response = test_app(Some("secret"))
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(header::AUTHORIZATION, "Bearer secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn models_returns_aliases() {
        let response = test_app(None)
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["object"], "list");
        assert_eq!(json["data"][0]["id"], "tts-1");
    }

    #[tokio::test]
    async fn models_lists_tts_and_asr_aliases_together() {
        let response = asr_test_app(None)
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let ids: Vec<&str> = json["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["id"].as_str().unwrap())
            .collect();
        assert!(ids.contains(&"tts-1"));
        assert!(ids.contains(&"qwen3-asr-1.7b"));
        assert!(ids.contains(&"qwen3-asr"));
    }

    #[tokio::test]
    async fn validates_missing_input() {
        let response = post_speech(serde_json::json!({"model":"tts-1","voice":"alloy"})).await;
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn validates_too_long_input() {
        let response = post_speech(serde_json::json!({
            "model": "tts-1",
            "input": "a".repeat(4097),
            "voice": "alloy"
        }))
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn validates_speed() {
        let response = post_speech(serde_json::json!({
            "model": "tts-1",
            "input": "hello",
            "voice": "alloy",
            "speed": 4.01
        }))
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn validates_unknown_voice() {
        let response = post_speech(serde_json::json!({
            "model": "tts-1",
            "input": "hello",
            "voice": "missing"
        }))
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn rejects_unknown_format_at_json_layer() {
        let response = post_speech(serde_json::json!({
            "model": "tts-1",
            "input": "hello",
            "voice": "alloy",
            "response_format": "unknown"
        }))
        .await;
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn rejects_format_not_supported_by_service() {
        let response = post_speech(serde_json::json!({
            "model": "tts-1",
            "input": "hello",
            "voice": "alloy",
            "response_format": "opus"
        }))
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn returns_requested_wav_content_type() {
        let response = post_speech(serde_json::json!({
            "model": "tts-1",
            "input": "hello",
            "voice": "alloy",
            "response_format": "wav"
        }))
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
    }

    #[tokio::test]
    async fn error_shape_matches_openai_style() {
        let response =
            post_speech(serde_json::json!({"model":"missing","input":"hello","voice":"alloy"}))
                .await;
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["type"], "invalid_request_error");
        assert_eq!(json["error"]["param"], "model");
    }

    #[tokio::test]
    async fn transcriptions_requires_auth_when_key_is_configured() {
        let response = post_transcription(
            asr_test_app(Some("secret")),
            multipart_body(Some(&sample_wav()), &[("model", "qwen3-asr")]),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn transcriptions_rejects_unknown_model() {
        let response = post_transcription(
            asr_test_app(None),
            multipart_body(Some(&sample_wav()), &[("model", "whisper-1")]),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["type"], "invalid_request_error");
        assert_eq!(json["error"]["param"], "model");
    }

    #[tokio::test]
    async fn transcriptions_rejects_missing_model() {
        let response = post_transcription(
            asr_test_app(None),
            multipart_body(Some(&sample_wav()), &[]),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn transcriptions_rejects_missing_file() {
        let response = post_transcription(
            asr_test_app(None),
            multipart_body(None, &[("model", "qwen3-asr")]),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn transcriptions_rejects_unsupported_response_formats() {
        for format in ["verbose_json", "srt", "vtt"] {
            let response = post_transcription(
                asr_test_app(None),
                multipart_body(
                    Some(&sample_wav()),
                    &[("model", "qwen3-asr"), ("response_format", format)],
                ),
                None,
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{format}");
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(json["error"]["type"], "invalid_request_error");
            assert_eq!(json["error"]["param"], "response_format");
        }
    }

    #[tokio::test]
    async fn transcriptions_returns_error_when_asr_disabled() {
        let response = post_transcription(
            test_app(None),
            multipart_body(Some(&sample_wav()), &[("model", "qwen3-asr")]),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn transcriptions_happy_path_returns_json() {
        if !ffmpeg_available() {
            eprintln!("skipping transcription happy path: ffmpeg is not installed");
            return;
        }
        let response = post_transcription(
            asr_test_app(Some("secret")),
            multipart_body(
                Some(&sample_wav()),
                &[("model", "qwen3-asr-1.7b"), ("response_format", "json")],
            ),
            Some("secret"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["text"], "this is a mock transcription");
    }

    #[tokio::test]
    async fn transcriptions_text_format_returns_plain_text() {
        if !ffmpeg_available() {
            eprintln!("skipping transcription text-format test: ffmpeg is not installed");
            return;
        }
        let response = post_transcription(
            asr_test_app(None),
            multipart_body(
                Some(&sample_wav()),
                &[("model", "qwen3-asr"), ("response_format", "text")],
            ),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "text/plain");
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(
            String::from_utf8_lossy(&bytes),
            "this is a mock transcription"
        );
    }
}
