use anyhow::{bail, Context, Result};
use std::{
    collections::HashMap,
    env,
    path::{Path, PathBuf},
};

const DEFAULT_MODELS: [&str; 3] = ["tts-1", "tts-1-hd", "gpt-4o-mini-tts"];
const DEFAULT_ASR_MODELS: [&str; 2] = ["qwen3-asr-1.7b", "qwen3-asr"];

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub bind_addr: String,
    pub api_key: Option<String>,
    pub model_aliases: Vec<String>,
    pub voice_map: HashMap<String, i32>,
    pub max_concurrent_synthesis: usize,
    pub max_concurrent_inference: usize,
    pub tts: KokoroConfig,
    pub asr: Option<AsrConfig>,
    pub asr_model_aliases: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct KokoroConfig {
    pub model: String,
    pub voices: String,
    pub tokens: String,
    pub data_dir: String,
    pub lexicon: Option<String>,
    pub dict_dir: Option<String>,
    pub lang: Option<String>,
    pub provider: String,
    pub num_threads: i32,
    pub debug: bool,
}

/// Qwen3-ASR configuration. Enabled when ASR_MODEL_DIR is set.
#[derive(Debug, Clone)]
pub struct AsrConfig {
    pub model_dir: String,
    pub conv_frontend: String,
    pub encoder: String,
    pub decoder: String,
    pub tokenizer: String,
    pub max_total_len: i32,
    pub max_new_tokens: i32,
    pub provider: String,
    pub num_threads: i32,
    pub debug: bool,
}

impl AppConfig {
    pub fn from_env() -> Result<Self> {
        let mock_tts = env::var("MOCK_TTS").as_deref() == Ok("true");
        let bind_addr = env_or("BIND_ADDR", "0.0.0.0:8080");
        let api_key = optional_env("OPENAI_API_KEY");
        let model_aliases = parse_csv_env("MODEL_ALIASES").unwrap_or_else(|| {
            DEFAULT_MODELS
                .iter()
                .map(|model| (*model).to_owned())
                .collect()
        });
        if model_aliases.is_empty() {
            bail!("MODEL_ALIASES must contain at least one model alias");
        }

        let voice_map = load_voice_map()?;
        let max_concurrent_synthesis = env_or("MAX_CONCURRENT_SYNTHESIS", "1")
            .parse::<usize>()
            .context("MAX_CONCURRENT_SYNTHESIS must be a positive integer")?;
        if max_concurrent_synthesis == 0 {
            bail!("MAX_CONCURRENT_SYNTHESIS must be greater than zero");
        }
        // One inference budget covers both TTS and ASR. MAX_CONCURRENT_INFERENCE
        // takes precedence; MAX_CONCURRENT_SYNTHESIS stays as the fallback so
        // existing deployments keep working.
        let max_concurrent_inference = match optional_env("MAX_CONCURRENT_INFERENCE") {
            Some(raw) => raw
                .parse::<usize>()
                .context("MAX_CONCURRENT_INFERENCE must be a positive integer")?,
            None => max_concurrent_synthesis,
        };
        if max_concurrent_inference == 0 {
            bail!("MAX_CONCURRENT_INFERENCE must be greater than zero");
        }

        let tts = KokoroConfig {
            model: model_file(
                "KOKORO_MODEL",
                "KOKORO_MODEL_FILE",
                &["model.onnx"],
                mock_tts,
            )?,
            voices: model_file(
                "KOKORO_VOICES",
                "KOKORO_VOICES_FILE",
                &["voices.bin"],
                mock_tts,
            )?,
            tokens: model_file(
                "KOKORO_TOKENS",
                "KOKORO_TOKENS_FILE",
                &["tokens.txt"],
                mock_tts,
            )?,
            data_dir: model_dir(
                "KOKORO_DATA_DIR",
                "KOKORO_DATA_DIR_NAME",
                &["espeak-ng-data", "data/espeak-ng-data"],
                mock_tts,
            )?,
            lexicon: inferred_optional_files(
                "KOKORO_LEXICON",
                &["lexicon-us-en.txt", "lexicon-zh.txt"],
                mock_tts,
            )?,
            dict_dir: inferred_optional_dir("KOKORO_DICT_DIR", "dict", mock_tts)?,
            lang: optional_env("KOKORO_LANG"),
            provider: env_or("SHERPA_ONNX_PROVIDER", "cuda"),
            num_threads: env_or("SHERPA_ONNX_NUM_THREADS", "1")
                .parse::<i32>()
                .context("SHERPA_ONNX_NUM_THREADS must be an integer")?,
            debug: env_or("SHERPA_ONNX_DEBUG", "false")
                .parse::<bool>()
                .context("SHERPA_ONNX_DEBUG must be true or false")?,
        };

        // ASR is enabled when ASR_MODEL_DIR is set. Without it the server stays
        // TTS-only, exactly as before this feature existed. MOCK_ASR=true also
        // enables ASR (with the mock transcriber), so it must serve the same
        // model aliases even without model files.
        let mock_asr = env::var("MOCK_ASR").as_deref() == Ok("true");
        let (asr, asr_model_aliases) = if optional_env("ASR_MODEL_DIR").is_some() {
            let asr = AsrConfig::from_env()?;
            (Some(asr), asr_model_aliases()?)
        } else if mock_asr {
            (None, asr_model_aliases()?)
        } else {
            (None, Vec::new())
        };

        Ok(Self {
            bind_addr,
            api_key,
            model_aliases,
            voice_map,
            max_concurrent_synthesis,
            max_concurrent_inference,
            tts,
            asr,
            asr_model_aliases,
        })
    }
}

impl AsrConfig {
    fn from_env() -> Result<Self> {
        let model_dir = optional_env("ASR_MODEL_DIR")
            .context("ASR_MODEL_DIR is required when ASR is enabled")?;
        ensure_dir("ASR_MODEL_DIR", &model_dir)?;

        // sherpa-onnx defaults (512 / 128) truncate long conversational turns,
        // so serve generous defaults of our own.
        let max_total_len = env_or("ASR_MAX_TOTAL_LEN", "4096")
            .parse::<i32>()
            .context("ASR_MAX_TOTAL_LEN must be an integer")?;
        if max_total_len <= 0 {
            bail!("ASR_MAX_TOTAL_LEN must be greater than zero");
        }
        let max_new_tokens = env_or("ASR_MAX_NEW_TOKENS", "1024")
            .parse::<i32>()
            .context("ASR_MAX_NEW_TOKENS must be an integer")?;
        if max_new_tokens <= 0 {
            bail!("ASR_MAX_NEW_TOKENS must be greater than zero");
        }

        Ok(Self {
            conv_frontend: asr_model_path("ASR_CONV_FRONTEND", &model_dir, "conv_frontend.onnx", true)?,
            encoder: asr_model_path("ASR_ENCODER", &model_dir, "encoder.onnx", true)?,
            decoder: asr_model_path("ASR_DECODER", &model_dir, "decoder.onnx", true)?,
            tokenizer: asr_model_path("ASR_TOKENIZER", &model_dir, "tokenizer", false)?,
            model_dir,
            max_total_len,
            max_new_tokens,
            provider: env_or("SHERPA_ONNX_PROVIDER", "cuda"),
            num_threads: env_or("SHERPA_ONNX_NUM_THREADS", "1")
                .parse::<i32>()
                .context("SHERPA_ONNX_NUM_THREADS must be an integer")?,
            debug: env_or("SHERPA_ONNX_DEBUG", "false")
                .parse::<bool>()
                .context("SHERPA_ONNX_DEBUG must be true or false")?,
        })
    }
}

fn asr_model_path(env_key: &str, model_dir: &str, default_name: &str, must_be_file: bool) -> Result<String> {
    if let Some(value) = optional_env(env_key) {
        if must_be_file {
            ensure_file(env_key, &value)?;
        } else if !Path::new(&value).exists() {
            bail!("{env_key} does not point to an existing path: {value}");
        }
        return Ok(value);
    }

    let path = Path::new(model_dir).join(default_name);
    let value = path.to_string_lossy().into_owned();
    let present = if must_be_file { path.is_file() } else { path.exists() };
    if !present {
        bail!("{env_key} is not set and no default model file was found at {value}");
    }
    Ok(value)
}

fn asr_model_aliases() -> Result<Vec<String>> {
    let aliases = parse_csv_env("ASR_MODEL_ALIASES").unwrap_or_else(|| {
        DEFAULT_ASR_MODELS
            .iter()
            .map(|model| (*model).to_owned())
            .collect()
    });
    if aliases.is_empty() {
        bail!("ASR_MODEL_ALIASES must contain at least one model alias");
    }
    Ok(aliases)
}

fn load_voice_map() -> Result<HashMap<String, i32>> {
    let mut map = default_voice_map();
    if let Some(raw) = optional_env("VOICE_MAP_JSON") {
        let configured: HashMap<String, i32> = serde_json::from_str(&raw)
            .context("VOICE_MAP_JSON must be a JSON object of voice names to speaker ids")?;
        map.extend(
            configured
                .into_iter()
                .map(|(voice, id)| (voice.to_lowercase(), id)),
        );
    }
    Ok(map)
}

pub fn default_voice_map() -> HashMap<String, i32> {
    [
        ("alloy", 0),
        ("echo", 1),
        ("fable", 2),
        ("onyx", 3),
        ("nova", 4),
        ("shimmer", 5),
    ]
    .into_iter()
    .map(|(voice, id)| (voice.to_owned(), id))
    .collect()
}

fn parse_csv_env(key: &str) -> Option<Vec<String>> {
    optional_env(key).map(|value| {
        value
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(str::to_owned)
            .collect()
    })
}

fn model_file(
    explicit_key: &str,
    file_key: &str,
    defaults: &[&str],
    skip_exists_check: bool,
) -> Result<String> {
    if let Some(value) = optional_env(explicit_key) {
        if !skip_exists_check {
            ensure_file(explicit_key, &value)?;
        }
        return Ok(value);
    }

    let path = model_path(file_key, defaults)?;
    let value = path.to_string_lossy().into_owned();
    if !skip_exists_check {
        ensure_file(file_key, &value)?;
    }
    Ok(value)
}

fn model_dir(
    explicit_key: &str,
    name_key: &str,
    defaults: &[&str],
    skip_exists_check: bool,
) -> Result<String> {
    if let Some(value) = optional_env(explicit_key) {
        if !skip_exists_check {
            ensure_dir(explicit_key, &value)?;
        }
        return Ok(value);
    }

    let path = model_path(name_key, defaults)?;
    let value = path.to_string_lossy().into_owned();
    if !skip_exists_check {
        ensure_dir(name_key, &value)?;
    }
    Ok(value)
}

fn model_path(name_key: &str, defaults: &[&str]) -> Result<PathBuf> {
    let base = model_base_dir().context(
        "MODEL_DIR is required unless KOKORO_MODEL, KOKORO_VOICES, KOKORO_TOKENS, and KOKORO_DATA_DIR are set",
    )?;

    if let Some(name) = optional_env(name_key) {
        return Ok(base.join(name));
    }

    for candidate in defaults {
        let path = base.join(candidate);
        if path.exists() {
            return Ok(path);
        }
    }

    Ok(base.join(defaults[0]))
}

fn model_base_dir() -> Option<PathBuf> {
    let mut base = PathBuf::from(optional_env("MODEL_DIR")?);
    if let Some(model_name) = optional_env("MODEL_NAME") {
        base.push(model_name);
    }
    Some(base)
}

fn inferred_optional_files(
    explicit_key: &str,
    defaults: &[&str],
    skip_exists_check: bool,
) -> Result<Option<String>> {
    if let Some(value) = optional_env(explicit_key) {
        if !skip_exists_check {
            for path in value
                .split(',')
                .map(str::trim)
                .filter(|path| !path.is_empty())
            {
                ensure_file(explicit_key, path)?;
            }
        }
        return Ok(Some(value));
    }

    let Some(base) = model_base_dir() else {
        return Ok(None);
    };
    let paths: Vec<String> = defaults
        .iter()
        .map(|name| base.join(name))
        .filter(|path| path.is_file())
        .map(|path| path.to_string_lossy().into_owned())
        .collect();

    Ok((!paths.is_empty()).then(|| paths.join(",")))
}

fn inferred_optional_dir(
    explicit_key: &str,
    default_name: &str,
    skip_exists_check: bool,
) -> Result<Option<String>> {
    if let Some(value) = optional_env(explicit_key) {
        if !skip_exists_check {
            ensure_dir(explicit_key, &value)?;
        }
        return Ok(Some(value));
    }

    let Some(base) = model_base_dir() else {
        return Ok(None);
    };
    let path = base.join(default_name);
    Ok(path.is_dir().then(|| path.to_string_lossy().into_owned()))
}

fn ensure_file(key: &str, value: &str) -> Result<()> {
    let path = Path::new(value);
    if !path.is_file() {
        bail!("{key} does not point to an existing file: {value}");
    }
    Ok(())
}

fn ensure_dir(key: &str, value: &str) -> Result<()> {
    let path = Path::new(value);
    if !path.is_dir() {
        bail!("{key} does not point to an existing directory: {value}");
    }
    Ok(())
}

fn optional_env(key: &str) -> Option<String> {
    env::var(key).ok().filter(|value| !value.trim().is_empty())
}

fn env_or(key: &str, default: &str) -> String {
    env::var(key)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| default.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_voice_map_contains_openai_voice_names() {
        let map = default_voice_map();
        assert_eq!(map.get("alloy"), Some(&0));
        assert_eq!(map.get("shimmer"), Some(&5));
    }
}
