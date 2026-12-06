use serde_json::{json, Value};

use super::{Provider, ProviderRequest};

const URL: &str = "https://api.groq.com/openai/v1/chat/completions";

pub struct Groq;

impl Provider for Groq {
    fn id(&self) -> &'static str {
        "groq"
    }

    fn label(&self) -> &'static str {
        "Groq"
    }

    fn default_model(&self) -> &'static str {
        "llama-3.3-70b-versatile"
    }

    fn key_url(&self) -> &'static str {
        "https://console.groq.com/keys"
    }

    fn matches_api_key(&self, candidate: &str) -> bool {
        let trimmed = candidate.trim();
        trimmed.starts_with("gsk_") && trimmed.len() >= 20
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
            .ok_or_else(|| "Groq replied without any text.".to_string())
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
    use serde_json::json;

    #[test]
    fn builds_a_chat_completion_request() {
        let request = Groq.build_request("llama-3.3-70b-versatile", "fix it", "helo", "key-123");

        assert_eq!(request.url, URL);
        assert_eq!(
            request.headers,
            vec![
                ("authorization", "Bearer key-123".to_string()),
                ("content-type", "application/json".to_string()),
            ]
        );
        assert_eq!(
            request.body,
            json!({
                "model": "llama-3.3-70b-versatile",
                "temperature": 0.2,
                "max_tokens": 2048,
                "messages": [
                    { "role": "system", "content": "fix it" },
                    { "role": "user", "content": "helo" }
                ]
            })
        );
    }

    #[test]
    fn body_carries_the_selected_model() {
        let request = Groq.build_request("openai/gpt-oss-20b", "p", "t", "k");
        assert_eq!(request.body["model"], "openai/gpt-oss-20b");
    }

    #[test]
    fn extracts_the_assistant_message() {
        let response = json!({
            "choices": [{ "message": { "role": "assistant", "content": "hello" } }]
        });
        assert_eq!(Groq.extract_text(&response).unwrap(), "hello");
    }

    #[test]
    fn missing_content_is_a_readable_error() {
        let error = Groq.extract_text(&json!({ "choices": [] })).unwrap_err();
        assert!(error.contains("Groq"), "{error}");
    }
}
