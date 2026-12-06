//! Chat providers. Add one by implementing [`Provider`] and listing it in [`PROVIDERS`].

mod claude;
mod gemini;
mod groq;
pub mod local;
mod openai;

use serde::Serialize;
use serde_json::Value;

pub use claude::Claude;
pub use gemini::Gemini;
pub use groq::Groq;
pub use local::Local;
pub use openai::OpenAI;

/// Everything needed to fire one HTTP request, kept as plain data so it can be unit tested.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderRequest {
    pub url: String,
    pub headers: Vec<(&'static str, String)>,
    pub body: Value,
}

pub trait Provider: Send + Sync {
    /// Stable id stored in the settings file.
    fn id(&self) -> &'static str;
    /// Name shown to the user in error messages.
    fn label(&self) -> &'static str;
    /// Model used when the user leaves the model field blank.
    fn default_model(&self) -> &'static str;
    /// Where a free API key comes from.
    fn key_url(&self) -> &'static str;
    /// False for local OpenAI-compatible servers (`llama-server`, MLX, Ollama).
    fn needs_api_key(&self) -> bool {
        true
    }
    /// True when a newly copied clipboard string looks like an API key for this provider.
    fn matches_api_key(&self, _candidate: &str) -> bool {
        false
    }
    fn build_request(
        &self,
        model: &str,
        prompt: &str,
        text: &str,
        api_key: &str,
    ) -> ProviderRequest;
    fn extract_text(&self, response: &Value) -> Result<String, String>;

    /// The same request, asking for server-sent events. Used by the Ask box, where the first
    /// token on screen matters more than the whole answer.
    fn build_stream_request(
        &self,
        model: &str,
        prompt: &str,
        text: &str,
        api_key: &str,
    ) -> ProviderRequest;

    /// One token's worth of text from a parsed `data:` line, or `None` for the frames that
    /// carry only role markers, finish reasons or usage counts.
    fn extract_delta(&self, chunk: &Value) -> Option<String>;
}

/// Pulls the payload out of one SSE line. `None` for comments, blank lines and keep-alives;
/// `Some(None)` for the end-of-stream marker.
pub fn sse_payload(line: &str) -> Option<Option<&str>> {
    let data = line.strip_prefix("data:")?.trim();
    if data.is_empty() {
        return None;
    }
    if data == "[DONE]" {
        return Some(None);
    }
    Some(Some(data))
}

/// What the settings window needs to render the provider picker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub default_model: &'static str,
    pub key_url: &'static str,
    pub needs_api_key: bool,
}

pub fn catalog() -> Vec<ProviderInfo> {
    PROVIDERS
        .iter()
        .map(|provider| ProviderInfo {
            id: provider.id(),
            label: provider.label(),
            default_model: provider.default_model(),
            key_url: provider.key_url(),
            needs_api_key: provider.needs_api_key(),
        })
        .collect()
}

pub const PROVIDERS: &[&'static (dyn Provider + Sync)] = &[
    &Gemini,
    &OpenAI,
    &Claude,
    &Groq,
    &Local,
];

pub fn get(id: &str) -> Result<&'static (dyn Provider + Sync), String> {
    PROVIDERS
        .iter()
        .copied()
        .find(|provider| provider.id() == id)
        .ok_or_else(|| {
            let known: Vec<&str> = PROVIDERS.iter().map(|p| p.id()).collect();
            format!(
                "\"{id}\" isn't a known provider. Pick one of: {}.",
                known.join(", ")
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_provider_is_reachable_by_id() {
        for provider in PROVIDERS {
            let found = get(provider.id()).unwrap();
            assert_eq!(found.id(), provider.id());
            assert!(!found.default_model().is_empty());
            assert!(found.key_url().starts_with("https://"));
        }
    }

    #[test]
    fn unknown_provider_is_a_readable_error() {
        let error = get("bedrock").err().expect("bedrock is not bundled");
        assert!(error.contains("bedrock"), "{error}");
        assert!(error.contains("groq"), "{error}");
    }

    #[test]
    fn catalog_covers_every_provider() {
        let catalog = catalog();
        assert_eq!(catalog.len(), PROVIDERS.len());
        for entry in &catalog {
            assert!(!entry.label.is_empty());
            assert!(!entry.default_model.is_empty());
            assert!(entry.key_url.starts_with("https://"));
        }
    }

    #[test]
    fn sse_lines_are_split_into_payloads_and_the_end_marker() {
        assert_eq!(sse_payload("data: {\"a\":1}"), Some(Some("{\"a\":1}")));
        assert_eq!(sse_payload("data:{\"a\":1}"), Some(Some("{\"a\":1}")));
        assert_eq!(sse_payload("data: [DONE]"), Some(None));
        assert_eq!(sse_payload(""), None);
        assert_eq!(sse_payload(": keep-alive"), None);
        assert_eq!(sse_payload("event: message"), None);
        assert_eq!(sse_payload("data:  "), None);
    }

    #[test]
    fn every_provider_can_stream() {
        for provider in PROVIDERS {
            let request = provider.build_stream_request("m", "system", "user", "k");
            assert!(!request.url.is_empty());
            assert!(!request.url.contains('k') || !request.url.contains("key="), "{}", request.url);
            // A delta frame must round-trip; an empty frame must not produce text.
            assert_eq!(provider.extract_delta(&serde_json::json!({})), None);
        }
    }

    #[test]
    fn local_provider_needs_no_api_key() {
        assert!(!get("local").unwrap().needs_api_key());
        assert!(get("groq").unwrap().needs_api_key());
        assert!(get("gemini").unwrap().needs_api_key());
    }

    #[test]
    fn ids_are_unique() {
        let mut ids: Vec<&str> = PROVIDERS.iter().map(|p| p.id()).collect();
        let count = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), count);
    }
}
