use serde_json::{json, Value};

use super::{Provider, ProviderRequest};

const BASE: &str = "https://generativelanguage.googleapis.com/v1beta/models";

pub struct Gemini;

impl Provider for Gemini {
    fn id(&self) -> &'static str {
        "gemini"
    }

    fn label(&self) -> &'static str {
        "Gemini"
    }

    fn default_model(&self) -> &'static str {
        "gemini-2.5-flash"
    }

    fn key_url(&self) -> &'static str {
        "https://aistudio.google.com/apikey"
    }

    fn matches_api_key(&self, candidate: &str) -> bool {
        let trimmed = candidate.trim();
        trimmed.starts_with("AIza") && trimmed.len() >= 20
    }

    fn build_request(
        &self,
        model: &str,
        prompt: &str,
        text: &str,
        api_key: &str,
    ) -> ProviderRequest {
        let mut generation_config = json!({
            "temperature": 0.2,
            "maxOutputTokens": 1024
        });
        // Gemini 2.5 Flash spends 5-15s on hidden thinking tokens unless thinkingBudget is 0.
        if model.contains("2.5-flash") {
            generation_config["thinkingConfig"] = json!({ "thinkingBudget": 0 });
        }

        ProviderRequest {
            // The key travels in a header, never in the URL.
            url: format!("{BASE}/{model}:generateContent"),
            headers: vec![
                ("x-goog-api-key", api_key.to_string()),
                ("content-type", "application/json".to_string()),
            ],
            body: json!({
                "systemInstruction": { "parts": [{ "text": prompt }] },
                "contents": [{ "role": "user", "parts": [{ "text": text }] }],
                "generationConfig": generation_config
            }),
        }
    }

    fn build_stream_request(
        &self,
        model: &str,
        prompt: &str,
        text: &str,
        api_key: &str,
    ) -> ProviderRequest {
        let mut request = self.build_request(model, prompt, text, api_key);
        // Without alt=sse the streaming method returns one JSON array instead of events.
        request.url = format!("{BASE}/{model}:streamGenerateContent?alt=sse");
        request
    }

    fn extract_delta(&self, chunk: &Value) -> Option<String> {
        let parts = chunk
            .pointer("/candidates/0/content/parts")
            .and_then(Value::as_array)?;

        let text: String = parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect();

        if text.is_empty() {
            None
        } else {
            Some(text)
        }
    }

    fn extract_text(&self, response: &Value) -> Result<String, String> {
        let parts = response
            .pointer("/candidates/0/content/parts")
            .and_then(Value::as_array)
            .ok_or_else(|| "Gemini replied without any text.".to_string())?;

        let text: String = parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect();

        if text.is_empty() {
            return Err("Gemini replied without any text.".to_string());
        }
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn builds_a_generate_content_request() {
        let request = Gemini.build_request("gemini-2.5-flash", "fix it", "helo", "key-123");

        assert_eq!(
            request.url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        );
        assert_eq!(
            request.headers,
            vec![
                ("x-goog-api-key", "key-123".to_string()),
                ("content-type", "application/json".to_string()),
            ]
        );
        assert_eq!(
            request.body,
            json!({
                "systemInstruction": { "parts": [{ "text": "fix it" }] },
                "contents": [{ "role": "user", "parts": [{ "text": "helo" }] }],
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": 1024,
                    "thinkingConfig": { "thinkingBudget": 0 }
                }
            })
        );
    }

    #[test]
    fn never_puts_the_key_in_the_url() {
        let request = Gemini.build_request("gemini-2.5-flash", "p", "t", "secret-key");
        assert!(!request.url.contains("secret-key"));
    }

    #[test]
    fn extracts_and_joins_candidate_parts() {
        let response = json!({
            "candidates": [{
                "content": { "parts": [{ "text": "hello " }, { "text": "world" }] }
            }]
        });
        assert_eq!(Gemini.extract_text(&response).unwrap(), "hello world");
    }

    #[test]
    fn blocked_response_is_a_readable_error() {
        let response = json!({ "candidates": [{ "finishReason": "SAFETY" }] });
        let error = Gemini.extract_text(&response).unwrap_err();
        assert!(error.contains("Gemini"), "{error}");
    }
}
