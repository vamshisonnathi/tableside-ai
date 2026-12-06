//! Deepgram streaming: the opt-in cloud path for users who want the best accuracy.
//!
//! Both streams ride one socket: the microphone is channel 0 and the system output is channel 1,
//! so `channel_index` in each response carries the speaker exactly. No diarization is involved.
//!
//! Endpoint, auth scheme and response shape are from Deepgram's own docs, not inferred:
//! `wss://api.deepgram.com/v1/listen`, `Authorization: Token <key>`, and a `Results` message
//! carrying `channel_index`, `is_final`, `start` and `channel.alternatives[0].transcript`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{HeaderName, HeaderValue};
use tokio_tungstenite::tungstenite::{Error as WsError, Message};

use super::{EventSink, Feed, Intake, Running, SttConfig, SttEngine, PUMP_INTERVAL};
use crate::transcript::{Speaker, TranscriptEvent};

pub const ENDPOINT: &str = "wss://api.deepgram.com/v1/listen";
pub const MODEL: &str = "nova-3";
/// The two streams are interleaved into one stereo frame.
pub const CHANNELS: u16 = 2;
pub const SAMPLE_RATE: u32 = 16_000;

/// Deepgram closes an idle socket; this keeps it open through a silent stretch of the call.
pub const KEEPALIVE: &str = r#"{"type":"KeepAlive"}"#;
/// Asks for the final results and a clean close when the session stops.
pub const CLOSE_STREAM: &str = r#"{"type":"CloseStream"}"#;

/// The socket to open, kept as plain data so it can be unit tested without a network.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepgramRequest {
    pub url: String,
    pub headers: Vec<(&'static str, String)>,
}

pub fn build_request(api_key: &str) -> DeepgramRequest {
    // `punctuate` is not decoration: the precompute loop fires early when a final line from
    // "Them" ends in a question mark, which never happens on unpunctuated text.
    let query = [
        ("model", MODEL.to_string()),
        ("multichannel", "true".to_string()),
        ("interim_results", "true".to_string()),
        ("encoding", "linear16".to_string()),
        ("sample_rate", SAMPLE_RATE.to_string()),
        ("channels", CHANNELS.to_string()),
        ("punctuate", "true".to_string()),
    ]
    .iter()
    .map(|(key, value)| format!("{key}={value}"))
    .collect::<Vec<_>>()
    .join("&");

    DeepgramRequest {
        url: format!("{ENDPOINT}?{query}"),
        headers: vec![("authorization", format!("Token {api_key}"))],
    }
}

/// Interleaves the two 16 kHz mono streams into one stereo linear16 frame: mic left, system
/// right. A short stream is padded with silence so the channels never slide out of alignment.
pub fn interleave_linear16(mic: &[f32], system: &[f32]) -> Vec<u8> {
    let frames = mic.len().max(system.len());
    let mut out = Vec::with_capacity(frames * 4);
    for frame in 0..frames {
        for sample in [
            mic.get(frame).copied().unwrap_or(0.0),
            system.get(frame).copied().unwrap_or(0.0),
        ] {
            let scaled = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            out.extend_from_slice(&scaled.to_le_bytes());
        }
    }
    out
}

/// Reads one `Results` message. `None` for anything that isn't a transcript with words in it:
/// metadata, keep-alive acknowledgements, and the empty interims between utterances.
pub fn parse_results(message: &Value) -> Option<TranscriptEvent> {
    let text = message
        .pointer("/channel/alternatives/0/transcript")
        .and_then(Value::as_str)?
        .trim();
    if text.is_empty() {
        return None;
    }

    let channel = message
        .pointer("/channel_index/0")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let speaker = match channel {
        0 => Speaker::You,
        _ => Speaker::Them,
    };

    let start = message.get("start").and_then(Value::as_f64).unwrap_or(0.0);

    Some(TranscriptEvent {
        t_ms: (start.max(0.0) * 1000.0) as u64,
        speaker,
        speaker_label: None,
        text: text.to_string(),
        is_final: message
            .get("is_final")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        })
}

/// Turns a Deepgram failure into one sentence for the overlay.
pub fn describe_failure(status: Option<u16>, body: &str) -> String {
    let detail = serde_json::from_str::<Value>(body.trim())
        .ok()
        .and_then(|value| {
            value
                .get("message")
                .or_else(|| value.get("err_msg"))
                .and_then(Value::as_str)
                .map(str::to_string)
        });

    match (status, detail) {
        (Some(401), _) | (Some(403), _) => {
            "Deepgram rejected the API key. Check it in the Live Call settings.".to_string()
        }
        (Some(429), _) => "Deepgram is rate limiting this key. The session falls back to the \
local engine if you switch it in settings."
            .to_string(),
        (Some(status), Some(detail)) => format!("Deepgram refused the stream ({status}): {detail}"),
        (Some(status), None) => format!("Deepgram refused the stream ({status})."),
        (None, Some(detail)) => format!("Deepgram dropped the connection: {detail}"),
        (None, None) => {
            "Couldn't reach Deepgram. Check your internet connection, or switch to the local \
Whisper engine."
                .to_string()
        }
    }
}

/// Opens the socket, pumps both streams into it and reads transcripts back until `stop` is set.
async fn stream(
    api_key: String,
    mut feed: Feed,
    sink: EventSink,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let request = build_request(&api_key);

    let mut client_request = request
        .url
        .as_str()
        .into_client_request()
        .map_err(|e| format!("Couldn't build the Deepgram request: {e}"))?;
    for (name, value) in &request.headers {
        let header = HeaderName::from_static(name);
        let value = HeaderValue::from_str(value)
            .map_err(|_| "The Deepgram API key has characters that can't go in a header.".to_string())?;
        client_request.headers_mut().insert(header, value);
    }

    let (socket, _response) = connect_async(client_request)
        .await
        .map_err(|e| describe_ws_error(&e))?;
    let (mut writer, mut reader) = socket.split();

    // Sender: every tick, interleave whatever both streams captured and push it up.
    let pump_stop = Arc::clone(&stop);
    let pump_sink = sink.clone();
    let pump = tauri::async_runtime::spawn(async move {
        while !pump_stop.load(Ordering::Relaxed) {
            tokio::time::sleep(PUMP_INTERVAL).await;
            for problem in feed.new_errors() {
                pump_sink.note(problem);
            }
            let (mic, system) = feed.drain();

            let message = if mic.is_empty() && system.is_empty() {
                // Deepgram closes an idle socket, and a silent call is still a call.
                Message::text(KEEPALIVE)
            } else {
                Message::binary(interleave_linear16(&mic, &system))
            };

            if writer.send(message).await.is_err() {
                return;
            }
        }
        let _ = writer.send(Message::text(CLOSE_STREAM)).await;
        let _ = writer.close().await;
    });

    // Reader: one message per channel per utterance.
    while let Some(message) = reader.next().await {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let message = match message {
            Ok(message) => message,
            Err(error) => {
                pump.abort();
                return Err(describe_ws_error(&error));
            }
        };

        let Ok(text) = message.to_text() else { continue };
        let Ok(value) = serde_json::from_str::<Value>(text) else {
            continue;
        };

        if let Some(error) = value.get("type").and_then(Value::as_str) {
            if error == "Error" {
                sink.note(describe_failure(None, text));
                continue;
            }
        }

        if let Some(event) = parse_results(&value) {
            sink.emit(event);
        }
    }

    pump.abort();
    Ok(())
}

/// A handshake failure carries the HTTP response, which is where the real reason lives.
fn describe_ws_error(error: &WsError) -> String {
    match error {
        WsError::Http(response) => {
            let status = response.status().as_u16();
            let body = response
                .body()
                .as_ref()
                .map(|bytes| String::from_utf8_lossy(bytes).to_string())
                .unwrap_or_default();
            describe_failure(Some(status), &body)
        }
        WsError::ConnectionClosed | WsError::AlreadyClosed => {
            "Deepgram closed the connection.".to_string()
        }
        WsError::Io(io) => format!("Couldn't reach Deepgram: {io}. Check your connection."),
        other => format!("Deepgram connection failed: {other}"),
    }
}

pub struct Deepgram;

impl SttEngine for Deepgram {
    fn id(&self) -> &'static str {
        "deepgram"
    }

    fn label(&self) -> &'static str {
        "Deepgram nova-3 (cloud)"
    }

    fn latency(&self) -> &'static str {
        "~300ms behind live"
    }

    fn cloud(&self) -> bool {
        true
    }

    fn needs_api_key(&self) -> bool {
        true
    }

    fn intake(&self) -> Intake {
        Intake::Interleaved {
            sample_rate: SAMPLE_RATE,
            channels: CHANNELS,
        }
    }

    fn preflight(&self, config: &SttConfig) -> Result<(), String> {
        if config.deepgram_key.trim().is_empty() {
            return Err("Deepgram needs an API key. Add one in the Live Call settings, or pick \
the local Whisper engine."
                .to_string());
        }
        Ok(())
    }

    fn start(
        &self,
        _app: &tauri::AppHandle,
        config: &SttConfig,
        feed: Feed,
        sink: EventSink,
    ) -> Result<Running, String> {
        self.preflight(config)?;

        let stop = Arc::new(AtomicBool::new(false));
        let api_key = config.deepgram_key.trim().to_string();
        let engine_stop = Arc::clone(&stop);

        tauri::async_runtime::spawn(async move {
            if let Err(error) = stream(api_key, feed, sink.clone(), engine_stop).await {
                // The session keeps running on whatever is already transcribed.
                sink.note(error);
            }
        });

        Ok(Running { stop })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_request_is_built_exactly_as_the_docs_specify() {
        let request = build_request("dg-secret");
        assert_eq!(
            request.url,
            "wss://api.deepgram.com/v1/listen?model=nova-3&multichannel=true\
&interim_results=true&encoding=linear16&sample_rate=16000&channels=2&punctuate=true"
        );
        assert_eq!(
            request.headers,
            vec![("authorization", "Token dg-secret".to_string())]
        );
    }

    #[test]
    fn the_key_never_lands_in_the_url() {
        let request = build_request("dg-secret");
        assert!(!request.url.contains("dg-secret"), "{}", request.url);
    }

    #[test]
    fn mic_is_channel_zero_and_system_is_channel_one() {
        let bytes = interleave_linear16(&[1.0, 1.0], &[-1.0, -1.0]);
        assert_eq!(bytes.len(), 2 * 2 * 2, "two frames of stereo linear16");

        let frame0_left = i16::from_le_bytes([bytes[0], bytes[1]]);
        let frame0_right = i16::from_le_bytes([bytes[2], bytes[3]]);
        assert_eq!(frame0_left, i16::MAX);
        assert_eq!(frame0_right, -i16::MAX);
    }

    #[test]
    fn a_short_stream_is_padded_so_the_channels_stay_aligned() {
        let bytes = interleave_linear16(&[0.5, 0.5, 0.5], &[0.5]);
        assert_eq!(bytes.len(), 3 * 4);
        // Third frame: mic still has audio, system is silent.
        assert_ne!(i16::from_le_bytes([bytes[8], bytes[9]]), 0);
        assert_eq!(i16::from_le_bytes([bytes[10], bytes[11]]), 0);
    }

    #[test]
    fn samples_outside_the_range_are_clamped_not_wrapped() {
        let bytes = interleave_linear16(&[9.0], &[-9.0]);
        assert_eq!(i16::from_le_bytes([bytes[0], bytes[1]]), i16::MAX);
        assert_eq!(i16::from_le_bytes([bytes[2], bytes[3]]), -i16::MAX);
    }

    fn results(channel: u64, text: &str, is_final: bool, start: f64) -> Value {
        json!({
            "channel_index": [channel, 2],
            "duration": 3.58,
            "start": start,
            "is_final": is_final,
            "speech_final": is_final,
            "channel": {
                "alternatives": [{ "transcript": text, "confidence": 0.99 }]
            }
        })
    }

    #[test]
    fn channel_zero_becomes_you_and_channel_one_becomes_them() {
        let mine = parse_results(&results(0, "i can do the fourth", true, 1.5)).unwrap();
        assert_eq!(mine.speaker, Speaker::You);
        assert_eq!(mine.text, "i can do the fourth");
        assert_eq!(mine.t_ms, 1_500);
        assert!(mine.is_final);

        let theirs = parse_results(&results(1, "can you start on the fourth?", false, 3.02)).unwrap();
        assert_eq!(theirs.speaker, Speaker::Them);
        assert_eq!(theirs.t_ms, 3_020);
        assert!(!theirs.is_final);
    }

    #[test]
    fn empty_and_non_transcript_messages_are_ignored() {
        assert!(parse_results(&results(0, "", true, 0.0)).is_none());
        assert!(parse_results(&results(0, "   ", false, 0.0)).is_none());
        assert!(parse_results(&json!({ "type": "Metadata", "request_id": "abc" })).is_none());
        assert!(parse_results(&json!({})).is_none());
    }

    #[test]
    fn a_results_message_missing_its_fields_still_parses() {
        let sparse = json!({ "channel": { "alternatives": [{ "transcript": "hello" }] } });
        let event = parse_results(&sparse).unwrap();
        assert_eq!(event.speaker, Speaker::You);
        assert_eq!(event.t_ms, 0);
        assert!(!event.is_final);
    }

    #[test]
    fn failures_read_as_sentences() {
        let unauthorized = r#"{"category":"UNAUTHORIZED","message":"Authentication failed."}"#;
        let message = describe_failure(Some(401), unauthorized);
        assert!(message.contains("rejected the API key"), "{message}");

        assert!(describe_failure(Some(429), "").contains("rate limiting"));
        assert!(describe_failure(None, "").contains("internet connection"));
        assert!(describe_failure(Some(400), r#"{"message":"bad encoding"}"#).contains("bad encoding"));
    }

    #[test]
    fn preflight_refuses_to_start_without_a_key() {
        let mut config = SttConfig {
            engine: "deepgram".into(),
            whisper_model: String::new(),
            deepgram_key: "  ".into(),
            ..SttConfig::default()
        };
        let error = Deepgram.preflight(&config).unwrap_err();
        assert!(error.contains("API key"), "{error}");
        assert!(error.contains("Whisper"), "{error}");

        config.deepgram_key = "dg-secret".into();
        assert!(Deepgram.preflight(&config).is_ok());
    }

    #[test]
    fn intake_is_one_socket_carrying_two_channels() {
        assert_eq!(
            Deepgram.intake(),
            Intake::Interleaved {
                sample_rate: 16_000,
                channels: 2
            }
        );
    }

    #[test]
    fn the_protocol_messages_are_valid_json() {
        for message in [KEEPALIVE, CLOSE_STREAM] {
            let value: Value = serde_json::from_str(message).unwrap();
            assert!(value.get("type").is_some(), "{message}");
        }
    }
}
