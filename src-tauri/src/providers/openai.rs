//! OpenAI / ChatGPT provider.

use serde_json::{json, Value};

use super::{Provider, ProviderRequest};

const URL: &str = "https://api.openai.com/v1/chat/completions";

pub struct OpenAI;

impl Provider for OpenAI {
    fn id(&self) -> &'static str {
        "openai"
    }

    fn label(&self) -> &'static str {
        "ChatGPT (OpenAI)"
    }

    fn default_model(&self) -> &'static str {
        "gpt-4o-mini"
    }

    fn key_url(&self) -> &'static str {
        "https://platform.openai.com/api-keys"
    }

    fn matches_api_key(&self, candidate: &str) -> bool {
        let trimmed = candidate.trim();
        trimmed.starts_with("sk-") && !trimmed.starts_with("sk-ant-") && trimmed.len() >= 20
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
                ("authorization", format!("Bearer {api_key}")),
                ("content-type", "application/json".to_string()),
            ],
            body: json!({
                "model": model,
                "temperature": 0.2,
                "max_tokens": 2048,
                "messages": [
                    { "role": "system", "content": prompt },
                    { "role": "user", "content": text }
                ]
            }),
        }
    }

    fn extract_text(&self, response: &Value) -> Result<String, String> {
        response
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| "OpenAI replied without any text.".to_string())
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
    fn builds_openai_request_with_auth_header() {
        let req = OpenAI.build_request("gpt-4o-mini", "fix it", "helo", "sk-test-1234567890123456");
        assert_eq!(req.url, URL);
        assert_eq!(req.body["model"], "gpt-4o-mini");
        assert!(req.headers.iter().any(|(k, v)| *k == "authorization" && v.starts_with("Bearer ")));
    }

    #[test]
    fn distinguishes_openai_keys_from_claude_keys() {
        assert!(OpenAI.matches_api_key("sk-proj-12345678901234567890"));
        assert!(!OpenAI.matches_api_key("sk-ant-api03-12345678901234567890"));
    }
}
