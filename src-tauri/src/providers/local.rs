//! Local OpenAI-compatible LLM provider (`llama-server`, MLX server, LM Studio, Ollama).
//!
//! Designed for zero-cloud privacy and low-latency local inference on Apple Silicon / laptops:
//! - Requires no API key (`needs_api_key() == false`).
//! - Enables `cache_prompt: true` so `llama-server` keeps the static system prompt + meeting
//!   context hot in the KV cache across live turns, only prefilling new transcript tokens.

use serde_json::{json, Value};

use super::{Provider, ProviderRequest};

pub const DEFAULT_ENDPOINT: &str = "http://127.0.0.1:8080/v1/chat/completions";
pub const DEFAULT_MODEL: &str = "qwen2.5-3b-instruct";

pub struct Local;

impl Local {
    pub fn build_endpoint_request(
        endpoint: &str,
        model: &str,
        prompt: &str,
        text: &str,
        api_key: &str,
        stream: bool,
    ) -> ProviderRequest {
        let url = normalize_endpoint(endpoint);
        let mut headers = vec![("content-type", "application/json".to_string())];
        let trimmed_key = api_key.trim();
        if !trimmed_key.is_empty() {
            headers.push(("authorization", format!("Bearer {trimmed_key}")));
        }

        let mut body = json!({
            "model": model,
            "temperature": 0.2,
            "max_tokens": 512,
            // Instructs llama.cpp's llama-server to reuse the KV cache for the matching leading
            // system + meeting-context prefix across turns.
            "cache_prompt": true,
            "messages": [
                { "role": "system", "content": prompt },
                { "role": "user", "content": text }
            ]
        });

        if stream {
            body["stream"] = Value::Bool(true);
        }

        ProviderRequest { url, headers, body }
    }
}

pub fn normalize_endpoint(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return DEFAULT_ENDPOINT.to_string();
    }
    if trimmed.ends_with("/chat/completions") {
        return trimmed.to_string();
    }
    if trimmed.ends_with("/v1") {
        return format!("{trimmed}/chat/completions");
    }
    format!("{trimmed}/v1/chat/completions")
}

impl Provider for Local {
    fn id(&self) -> &'static str {
        "local"
    }

    fn label(&self) -> &'static str {
        "Local (llama-server / MLX / Ollama)"
    }

    fn default_model(&self) -> &'static str {
        DEFAULT_MODEL
    }

    fn key_url(&self) -> &'static str {
        "https://huggingface.co/models?library=gguf"
    }

    fn needs_api_key(&self) -> bool {
        false
    }

    fn build_request(
        &self,
        model: &str,
        prompt: &str,
        text: &str,
        api_key: &str,
    ) -> ProviderRequest {
        Self::build_endpoint_request(DEFAULT_ENDPOINT, model, prompt, text, api_key, false)
    }

    fn extract_text(&self, response: &Value) -> Result<String, String> {
        response
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| "The local model replied without any text.".to_string())
    }

    fn build_stream_request(
        &self,
        model: &str,
        prompt: &str,
        text: &str,
        api_key: &str,
    ) -> ProviderRequest {
        Self::build_endpoint_request(DEFAULT_ENDPOINT, model, prompt, text, api_key, true)
    }

    fn extract_delta(&self, chunk: &Value) -> Option<String> {
        chunk
            .pointer("/choices/0/delta/content")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_base_and_full_endpoints() {
        assert_eq!(normalize_endpoint(""), DEFAULT_ENDPOINT);
        assert_eq!(
            normalize_endpoint("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434/v1/chat/completions"
        );
        assert_eq!(
            normalize_endpoint("http://localhost:1234/v1/"),
            "http://localhost:1234/v1/chat/completions"
        );
        assert_eq!(
            normalize_endpoint("http://127.0.0.1:8080/v1/chat/completions"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
    }

    #[test]
    fn local_provider_needs_no_key_and_enables_kv_cache_reuse() {
        assert!(!Local.needs_api_key());

        let req = Local::build_endpoint_request(
            "http://127.0.0.1:8080",
            "qwen2.5-3b-instruct",
            "system prefix",
            "user tail",
            "",
            true,
        );
        assert_eq!(req.url, "http://127.0.0.1:8080/v1/chat/completions");
        assert_eq!(req.headers, vec![("content-type", "application/json".to_string())]);
        assert_eq!(req.body["cache_prompt"], true);
        assert_eq!(req.body["stream"], true);
    }

    #[test]
    fn extracts_message_and_stream_delta() {
        let resp = json!({ "choices": [{ "message": { "content": "ok" } }] });
        assert_eq!(Local.extract_text(&resp).unwrap(), "ok");

        let delta = json!({ "choices": [{ "delta": { "content": "hi" } }] });
        assert_eq!(Local.extract_delta(&delta), Some("hi".to_string()));
        assert_eq!(Local.extract_delta(&json!({ "choices": [{ "delta": {} }] })), None);
    }
}
