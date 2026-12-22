use crate::config::AsrConfig;
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use sherpa_onnx::{OfflineQwen3ASRModelConfig, OfflineRecognizer, OfflineRecognizerConfig};
use std::{sync::Arc, time::Instant};
use tokio::sync::Semaphore;
use tracing::info;

#[async_trait]
pub trait Transcriber: Send + Sync {
    async fn transcribe(&self, samples: &[f32], sample_rate: i32) -> Result<String>;
}

pub struct SherpaTranscriber {
    recognizer: Arc<OfflineRecognizer>,
    semaphore: Arc<Semaphore>,
    model_label: String,
}

pub struct MockTranscriber;

#[async_trait]
impl Transcriber for MockTranscriber {
    async fn transcribe(&self, _samples: &[f32], _sample_rate: i32) -> Result<String> {
        Ok("this is a mock transcription".to_owned())
    }
}

impl SherpaTranscriber {
    pub fn new(config: &AsrConfig, semaphore: Arc<Semaphore>) -> Result<Self> {
        let mut recognizer_config = OfflineRecognizerConfig::default();
        recognizer_config.model_config.qwen3_asr = OfflineQwen3ASRModelConfig {
            conv_frontend: Some(config.conv_frontend.clone()),
            encoder: Some(config.encoder.clone()),
            decoder: Some(config.decoder.clone()),
            tokenizer: Some(config.tokenizer.clone()),
            max_total_len: config.max_total_len,
            max_new_tokens: config.max_new_tokens,
            ..Default::default()
        };
        // Qwen3-ASR ships its own tokenizer; sherpa-onnx expects an empty
        // tokens entry for this model family (see the upstream qwen3_asr.rs
        // example).
        recognizer_config.model_config.tokens = Some(String::new());
        recognizer_config.model_config.provider = Some(config.provider.clone());
        recognizer_config.model_config.num_threads = config.num_threads;
        recognizer_config.model_config.debug = config.debug;

        let recognizer = OfflineRecognizer::create(&recognizer_config)
            .ok_or_else(|| anyhow!("failed to create sherpa-onnx OfflineRecognizer for Qwen3-ASR"))?;
        Ok(Self {
            recognizer: Arc::new(recognizer),
            semaphore,
            model_label: "qwen3-asr".to_owned(),
        })
    }
}

#[async_trait]
impl Transcriber for SherpaTranscriber {
    async fn transcribe(&self, samples: &[f32], sample_rate: i32) -> Result<String> {
        let _permit = self
            .semaphore
            .acquire()
            .await
            .context("transcription semaphore was closed")?;
        let recognizer = Arc::clone(&self.recognizer);
        let samples = samples.to_vec();
        let started = Instant::now();

        let text = tokio::task::spawn_blocking(move || {
            let stream = recognizer.create_stream();
            stream.accept_waveform(sample_rate, &samples);
            recognizer.decode(&stream);
            stream
                .get_result()
                .map(|result| result.text)
                .ok_or_else(|| anyhow!("sherpa-onnx failed to transcribe audio"))
        })
        .await
        .context("transcription worker panicked")??;

        info!(
            duration_s = started.elapsed().as_secs_f64(),
            chars = text.chars().count(),
            model = %self.model_label,
            "transcription completed"
        );
        Ok(text)
    }
}
