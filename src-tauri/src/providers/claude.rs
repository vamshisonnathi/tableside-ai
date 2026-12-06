//! Anthropic Claude provider.

use serde_json::{json, Value};

use super::{Provider, ProviderRequest};

const URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";

pub struct Claude;

impl Provider for Claude {
    fn id(&self) -> &'static str {
        "claude"
    }

    fn label(&self) -> &'static str {
        "Claude (Anthropic)"
    }

    fn default_model(&self) -> &'static str {
        "claude-3-5-haiku-latest"
    }

    fn key_url(&self) -> &'static str {
        "https://console.anthropic.com/settings/keys"
    }

    fn matches_api_key(&self, candidate: &str) -> bool {
        let trimmed = candidate.trim();
        trimmed.starts_with("sk-ant-") && trimmed.len() >= 20
    }

    fn build_request(
        &self,
        model: &str,
        prompt: &str,
        text: &str,
        api_key: &str,
    ) -> ProviderRequest {
        ProviderRequest {
            url: URL.to_string(),
            headers: vec![
                ("x-api-key", api_key.to_string()),
                ("anthropic-version", ANTHROPIC_VERSION.to_string()),
                ("content-type", "application/json".to_string()),
            ],
            body: json!({
                "model": model,
                "max_tokens": 2048,
                "temperature": 0.2,
                "system": prompt,
                "messages": [
                    { "role": "user", "content": text }
                ]
            }),
        }
    }

    fn extract_text(&self, response: &Value) -> Result<String, String> {
        let content = response
            .get("content")
            .and_then(Value::as_array)
            .ok_or_else(|| "Claude replied without any text.".to_string())?;

        let text: String = content
            .iter()
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect();

        if text.is_empty() {
            return Err("Claude replied without any text.".to_string());
        }
        Ok(text)
    }

    fn build_stream_request(
        &self,
        model: &str,
        prompt: &str,
        text: &str,
        api_key: &str,
    ) -> ProviderRequest {
        let mut request = self.build_request(model, prompt, text, api_key);
        request.body["stream"] = Value::Bool(true);
        request
    }

    fn extract_delta(&self, chunk: &Value) -> Option<String> {
        chunk
            .pointer("/delta/text")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_anthropic_messages_request() {
        let req = Claude.build_request(
            "claude-3-5-haiku-latest",
            "fix it",
            "helo",
            "sk-ant-api03-1234567890123456",
        );
        assert_eq!(req.url, URL);
        assert_eq!(req.body["system"], "fix it");
        assert!(req.headers.iter().any(|(k, _)| *k == "x-api-key"));
        assert!(!req.url.contains("sk-ant"));
    }

    #[test]
    fn extracts_claude_text_and_stream_delta() {
        let resp = json!({
            "content": [{ "type": "text", "text": "hello world" }]
        });
        assert_eq!(Claude.extract_text(&resp).unwrap(), "hello world");

        let delta = json!({
            "type": "content_block_delta",
            "delta": { "type": "text_delta", "text": "hi" }
        });
        assert_eq!(Claude.extract_delta(&delta), Some("hi".to_string()));
    }
}
