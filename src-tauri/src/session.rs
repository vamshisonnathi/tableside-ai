//! One live call session: audio in, transcript out, and an answer that is always already there.
//!
//! The answer is produced on a timer (or immediately on a question / substantive turn) rather
//! than waiting until the user asks for it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tableside_ai_audio::Source;
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};
use tokio::sync::{broadcast, Notify};

use crate::precompute::{self, AskLog, AssistantMode, Gate, QaPair};
use crate::providers;
use crate::settings::{self, LiveSettings, Settings};
use crate::stt::{self, EventSink, Feed, Intake, SttConfig};
use crate::transcript::{Speaker, Transcript, TranscriptEvent, SUMMARY_SYSTEM};

/// Start and stop a session.
pub const HOTKEY_TOGGLE: &str = "CmdOrCtrl+Shift+L";
/// Focus the ask box.
pub const HOTKEY_ASK: &str = "CmdOrCtrl+Shift+A";
/// Shown once per session. Not configurable, by design.
pub const CONSENT_NOTICE: &str = "Recording this call. Make sure you have consent.";

pub const OVERLAY_LABEL: &str = "overlay";

pub const EVENT_TRANSCRIPT: &str = "live://transcript";
pub const EVENT_ANSWER: &str = "live://answer";
pub const EVENT_ANSWER_DELTA: &str = "live://answer-delta";
pub const EVENT_ANSWER_DONE: &str = "live://answer-done";
pub const EVENT_NOTE: &str = "live://note";
pub const EVENT_STATE: &str = "live://state";
pub const EVENT_DELTA: &str = "live://delta";
pub const EVENT_FOCUS_ASK: &str = "live://focus-ask";

/// The precompute loop wakes this often and fires when the interval is up or a question landed.
const TICK: Duration = Duration::from_secs(1);
/// Cooldown after a failed summary call so a down/rate-limited provider isn't retried every 1s.
const SUMMARY_ERROR_BACKOFF: Duration = Duration::from_secs(60);
const CHANNEL_CAPACITY: usize = 512;

pub struct Live {
    session: Mutex<Option<Session>>,
    transcript: Mutex<Transcript>,
    gate: Mutex<Gate>,
    asks: Mutex<AskLog>,
    answer: Mutex<Option<Answer>>,
    mode: Mutex<AssistantMode>,
    precompute_cancel: Mutex<Option<Arc<Notify>>>,
    renames: Mutex<HashMap<String, String>>,
}

impl Default for Live {
    fn default() -> Self {
        Self {
            session: Mutex::new(None),
            transcript: Mutex::new(Transcript::default()),
            gate: Mutex::new(Gate::default()),
            asks: Mutex::new(AskLog::default()),
            answer: Mutex::new(None),
            mode: Mutex::new(AssistantMode::Off),
            precompute_cancel: Mutex::new(None),
            renames: Mutex::new(HashMap::new()),
        }
    }
}

struct Session {
    started: Instant,
    /// Stops the precompute loop and signals the engine to stop.
    stop: Arc<AtomicBool>,
    /// Stops the STT engine.
    engine_stop: Arc<AtomicBool>,
    /// Set when a question needs an answer before the next tick.
    fire: Arc<AtomicBool>,
    engine: String,
}

struct Answer {
    text: String,
    at: Instant,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Line {
    pub t_ms: u64,
    pub speaker: String,
    pub lane: &'static str,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct TranscriptPayload {
    pub t_ms: u64,
    pub speaker: String,
    pub lane: &'static str,
    pub text: String,
    pub is_final: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    pub running: bool,
    pub engine: String,
    pub mode: &'static str,
    pub lines: Vec<Line>,
    pub interim_you: String,
    pub interim_them: String,
    pub answer: Option<String>,
    pub answer_age_ms: Option<u64>,
    pub asks: Vec<QaPair>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct AnswerPayload {
    text: String,
    age_ms: u64,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct StatePayload {
    running: bool,
    mode: &'static str,
}

/// A panicked lock must not take the feature down with it.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn cancel_inflight_precompute(live: &Live) {
    if let Some(notify) = lock(&live.precompute_cancel).take() {
        notify.notify_waiters();
    }
}

pub fn snapshot(app: &AppHandle) -> Snapshot {
    let live = app.state::<Live>();
    let transcript = lock(&live.transcript);
    let session = lock(&live.session);
    let answer = lock(&live.answer);
    let mode = *lock(&live.mode);

    let snapshot = Snapshot {
        running: session.is_some(),
        engine: session
            .as_ref()
            .map(|s| s.engine.clone())
            .unwrap_or_default(),
        mode: mode.as_str(),
        lines: transcript
            .finals()
            .iter()
            .map(|event| Line {
                t_ms: event.t_ms,
                speaker: event.display_speaker().to_string(),
                lane: event.speaker.label(),
                text: event.text.clone(),
            })
            .collect(),
        interim_you: transcript.interim(Speaker::You).to_string(),
        interim_them: transcript.interim(Speaker::Them).to_string(),
        answer: answer.as_ref().map(|a| a.text.clone()),
        answer_age_ms: answer.as_ref().map(|a| a.at.elapsed().as_millis() as u64),
        asks: lock(&live.asks).pairs().to_vec(),
    };
    snapshot
}

pub fn is_running(app: &AppHandle) -> bool {
    lock(&app.state::<Live>().session).is_some()
}

pub fn set_mode(app: &AppHandle, raw_mode: &str) -> Result<String, String> {
    let mode = precompute::parse_mode(raw_mode);
    let state = app.state::<Live>();
    *lock(&state.mode) = mode;
    cancel_inflight_precompute(&state);
    lock(&state.gate).reset();

    let running = if let Some(session) = lock(&state.session).as_ref() {
        if mode != AssistantMode::Off {
            session.fire.store(true, Ordering::Relaxed);
        }
        true
    } else {
        false
    };

    if let Ok(mut live_settings) = settings::load_live(app) {
        live_settings.assistant_mode = mode.as_str().to_string();
        let _ = settings::save_live(app, &live_settings.normalized());
    }

    let _ = app.emit(
        EVENT_STATE,
        StatePayload {
            running,
            mode: mode.as_str(),
        },
    );
    Ok(mode.as_str().to_string())
}

/// Everything that must be true before audio starts, checked in the order that gives the most
/// useful error: engine first, then the provider that has to answer, then the devices.
pub fn start(app: &AppHandle) -> Result<(), String> {
    if is_running(app) {
        return Err("A session is already running.".to_string());
    }

    let live_settings = settings::load_live(app)?.normalized();
    let engine = stt::get(&live_settings.engine)?;
    let config = SttConfig {
        engine: live_settings.engine.clone(),
        whisper_model: live_settings.whisper_model.clone(),
        deepgram_key: live_settings.deepgram_key.clone(),
        vad_mode: live_settings.vad_mode.clone(),
        vad_pause_ms: live_settings.vad_pause_ms,
    };
    engine.preflight(&config)?;

    let chat = live_settings.resolve_provider(&settings::load(app)?.normalized());
    let provider = providers::get(&chat.provider)?;
    if provider.needs_api_key() && chat.api_key.is_empty() {
        return Err("Add an API key in the TableSide AI window first — or switch the provider to \
Local for offline mode."
            .to_string());
    }

    // A stream that fails to open is a warning, not the end of the session.
    let mut warnings = Vec::new();
    let mic = match tableside_ai_audio::spawn(Source::Mic, optional(&live_settings.mic_device)) {
        Ok(stream) => Some(stream),
        Err(error) => {
            warnings.push(format!("Your microphone isn't being recorded. {error}"));
            None
        }
    };
    let system = match tableside_ai_audio::spawn(Source::System, optional(&live_settings.system_device))
    {
        Ok(stream) => Some(stream),
        Err(error) => {
            warnings.push(format!("The other side isn't being recorded. {error}"));
            None
        }
    };

    if let Intake::Interleaved { sample_rate, .. } = engine.intake() {
        if sample_rate != tableside_ai_audio::TARGET_RATE {
            return Err(format!(
                "{} wants {sample_rate} Hz audio, but TableSide AI captures {} Hz.",
                engine.label(),
                tableside_ai_audio::TARGET_RATE
            ));
        }
    }

    let feed = Feed::new(mic, system);
    if feed.is_empty() {
        return Err(format!(
            "Neither audio stream could start, so there is nothing to transcribe. {}",
            warnings.join(" ")
        ));
    }

    let (events, _) = broadcast::channel(CHANNEL_CAPACITY);
    let (notes, _) = broadcast::channel(CHANNEL_CAPACITY);
    let sink = EventSink {
        events: events.clone(),
        notes: notes.clone(),
    };

    let running = engine.start(app, &config, feed, sink.clone())?;

    let initial_mode = precompute::parse_mode(&live_settings.assistant_mode);
    let state = app.state::<Live>();
    lock(&state.transcript).clear();
    lock(&state.gate).reset();
    lock(&state.asks).clear();
    lock(&state.renames).clear();
    *lock(&state.answer) = None;
    *lock(&state.mode) = initial_mode;
    cancel_inflight_precompute(&state);

    let stop = Arc::new(AtomicBool::new(false));
    let fire = Arc::new(AtomicBool::new(false));
    *lock(&state.session) = Some(Session {
        started: Instant::now(),
        stop: Arc::clone(&stop),
        engine_stop: Arc::clone(&running.stop),
        fire: Arc::clone(&fire),
        engine: engine.label().to_string(),
    });

    spawn_bridge(
        app.clone(),
        events.subscribe(),
        notes.subscribe(),
        Arc::clone(&fire),
    );
    let provider_id = chat.provider.clone();
    if provider_id == "local" {
        let warm_app = app.clone();
        tauri::async_runtime::spawn(async move {
            let runtime = crate::models::detect_local_runtimes(&warm_app).await;
            if runtime.active_endpoint.is_none() {
                let _ = warm_app.emit(
                    EVENT_NOTE,
                    "Starting 100% local AI in the background…".to_string(),
                );
                match crate::ensure_local_llm_ready(&warm_app).await {
                    Ok((_, msg)) => {
                        let _ = warm_app.emit(EVENT_NOTE, msg);
                    }
                    Err(err) => {
                        let _ = warm_app.emit(EVENT_NOTE, err);
                    }
                }
            }
        });
    }
    spawn_precompute(
        app.clone(),
        chat,
        live_settings,
        Arc::clone(&stop),
        Arc::clone(&fire),
    );

    let _ = app.emit(
        EVENT_STATE,
        StatePayload {
            running: true,
            mode: initial_mode.as_str(),
        },
    );
    crate::diagnostics::log_line(
        app,
        &format!(
            "live session started (engine={}, provider={}, mode={})",
            engine.id(),
            provider_id,
            initial_mode.as_str()
        ),
    );

    // Every session, before anything is recorded on screen.
    crate::toast(app, CONSENT_NOTICE);
    sink.note(CONSENT_NOTICE);
    for warning in warnings {
        sink.note(warning);
    }

    Ok(())
}

pub fn stop(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<Live>();
    let session = lock(&state.session).take();

    let Some(session) = session else {
        return Err("No session is running.".to_string());
    };

    session.stop.store(true, Ordering::Relaxed);
    session.engine_stop.store(true, Ordering::Relaxed);
    cancel_inflight_precompute(&state);

    let mode = lock(&state.mode).as_str();
    let _ = app.emit(
        EVENT_STATE,
        StatePayload {
            running: false,
            mode,
        },
    );
    crate::diagnostics::log_line(app, "live session stopped");
    Ok(())
}

/// One-click live actions: `"answer"`, `"questions"`, or `"recap"`. Works both while recording
/// and right after stopping (as long as transcript context exists in memory).
pub async fn trigger_action(app: AppHandle, action: String) -> Result<(), String> {
    let state = app.state::<Live>();
    cancel_inflight_precompute(&state);

    let live_settings = settings::load_live(&app)?.normalized();
    let mut chat = live_settings.resolve_provider(&settings::load(&app)?.normalized());
    let provider = providers::get(&chat.provider)?;
    if provider.needs_api_key() && chat.api_key.is_empty() {
        return Err("Connect an AI provider first (Google, ChatGPT, Claude, Groq, or Offline).".to_string());
    }
    if chat.provider == "local" {
        let runtime = crate::models::detect_local_runtimes(&app).await;
        if let Some(url) = runtime.active_endpoint {
            chat.local_endpoint = url;
        } else {
            let (url, _) = crate::ensure_local_llm_ready(&app).await?;
            chat.local_endpoint = url;
        }
    }

    let is_empty = lock(&state.transcript).finals().is_empty()
        && lock(&state.transcript).interim(Speaker::You).is_empty()
        && lock(&state.transcript).interim(Speaker::Them).is_empty();
    if is_empty {
        return Err("No conversation transcribed yet — click Start Listening first.".to_string());
    }

    let context = lock(&state.transcript).context(live_settings.context_secs);
    let retrieved = precompute::retrieve_context(
        &live_settings.meeting_context,
        &context,
        precompute::MAX_PINNED_CONTEXT_CHARS,
    );

    let (base_system, label, user_prompt) = match action.trim() {
        "questions" => (
            precompute::ACTION_QUESTIONS_SYSTEM,
            "Questions to ask them",
            format!("{context}\n\nSuggest the best follow-up questions I should ask them right now."),
        ),
        "recap" => (
            precompute::RECAP_SYSTEM,
            "Recap & action items",
            format!("{context}\n\nSummarize the conversation and any action items so far."),
        ),
        _ => (
            precompute::ACTION_ANSWER_SYSTEM,
            "Suggested answer",
            format!("{context}\n\nWhat should I answer or say right now?"),
        ),
    };

    let system = precompute::build_system_prompt(base_system, &retrieved);
    let streaming = app.clone();
    let answer = crate::stream_completion(&chat, &system, &user_prompt, move |delta| {
        let _ = streaming.emit(EVENT_DELTA, delta.to_string());
    })
    .await?;

    let t_ms = lock(&state.session)
        .as_ref()
        .map(|session| session.started.elapsed().as_millis() as u64)
        .unwrap_or(0);

    lock(&state.asks).push(QaPair {
        t_ms,
        question: label.to_string(),
        answer: answer.clone(),
    });
    *lock(&state.answer) = Some(Answer {
        text: answer.clone(),
        at: Instant::now(),
    });
    let _ = app.emit(
        EVENT_ANSWER,
        AnswerPayload {
            text: answer,
            age_ms: 0,
        },
    );
    Ok(())
}

pub fn clear(app: &AppHandle) {
    let state = app.state::<Live>();
    lock(&state.transcript).clear();
    lock(&state.gate).reset();
    lock(&state.asks).clear();
    lock(&state.renames).clear();
    *lock(&state.answer) = None;
    let mode = lock(&state.mode).as_str();
    let _ = app.emit(
        EVENT_STATE,
        StatePayload {
            running: is_running(app),
            mode,
        },
    );
}

pub fn rename_speaker(app: &AppHandle, from: &str, to: &str) -> Result<(), String> {
    let from = from.trim();
    let to = to.trim();
    if from.is_empty() || to.is_empty() {
        return Err("Enter a non-empty speaker name.".to_string());
    }
    let state = app.state::<Live>();
    {
        let mut map = lock(&state.renames);
        for mapped in map.values_mut() {
            if mapped == from {
                *mapped = to.to_string();
            }
        }
        map.insert(from.to_string(), to.to_string());
    }
    lock(&state.transcript).rename_speaker(from, to);
    let mode = lock(&state.mode).as_str();
    let _ = app.emit(
        EVENT_STATE,
        StatePayload {
            running: is_running(app),
            mode,
        },
    );
    Ok(())
}

/// The transcript and the questions, as one markdown document.
pub fn export_markdown(app: &AppHandle) -> String {
    let state = app.state::<Live>();
    let transcript = lock(&state.transcript);
    let asks = lock(&state.asks);

    let mut out = String::from("# Call notes\n\n");
    out.push_str(&transcript.export_markdown());
    let questions = asks.export_markdown();
    if !questions.is_empty() {
        out.push('\n');
        out.push_str(&questions);
    }
    out
}

pub fn import_markdown(app: &AppHandle, raw: &str) -> Result<usize, String> {
    let state = app.state::<Live>();
    lock(&state.gate).reset();
    lock(&state.asks).clear();
    lock(&state.renames).clear();
    *lock(&state.answer) = None;

    let count = lock(&state.transcript).import_markdown(raw);
    if count == 0 {
        return Err("No transcript lines found in that file.".to_string());
    }

    let mode = lock(&state.mode).as_str();
    let _ = app.emit(
        EVENT_STATE,
        StatePayload {
            running: is_running(app),
            mode,
        },
    );
    Ok(count)
}

/// Reads the engine's broadcast channels until the engine closes them (after flushing its final
/// audio on stop), keeping the rolling buffer current and forwarding events to the overlay.
fn spawn_bridge(
    app: AppHandle,
    mut events: broadcast::Receiver<TranscriptEvent>,
    mut notes: broadcast::Receiver<String>,
    fire: Arc<AtomicBool>,
) {
    let note_app = app.clone();
    tauri::async_runtime::spawn(async move {
        loop {
            match notes.recv().await {
                Ok(note) => {
                    let _ = note_app.emit(EVENT_NOTE, note);
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    tauri::async_runtime::spawn(async move {
        loop {
            let mut event = match events.recv().await {
                Ok(event) => event,
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            };

            let state = app.state::<Live>();
            let resolved_speaker = {
                let raw = event.display_speaker().to_string();
                let map = lock(&state.renames);
                map.get(&raw).cloned().unwrap_or(raw)
            };
            event.speaker_label = Some(resolved_speaker.clone());

            let mode = *lock(&state.mode);
            if precompute::should_fast_trigger(&event, mode) {
                fire.store(true, Ordering::Relaxed);
            }

            let lane = event.speaker.label();
            lock(&state.transcript).push(event.clone());
            let _ = app.emit(
                EVENT_TRANSCRIPT,
                TranscriptPayload {
                    t_ms: event.t_ms,
                    speaker: resolved_speaker,
                    lane,
                    text: event.text,
                    is_final: event.is_final,
                },
            );
        }
    });
}

fn spawn_precompute(
    app: AppHandle,
    chat: Settings,
    live_settings: LiveSettings,
    stop: Arc<AtomicBool>,
    fire: Arc<AtomicBool>,
) {
    tauri::async_runtime::spawn(async move {
        let interval = Duration::from_secs(live_settings.precompute_secs);
        let window = live_settings.context_secs;
        let meeting_context = live_settings.meeting_context.clone();
        let started = Instant::now();
        let mut last_fire: Option<Instant> = None;
        let mut last_summary_err: Option<Instant> = None;

        while !stop.load(Ordering::Relaxed) {
            tokio::time::sleep(TICK).await;
            if stop.load(Ordering::Relaxed) {
                break;
            }

            let summary_cooling = last_summary_err
                .is_some_and(|at| at.elapsed() < SUMMARY_ERROR_BACKOFF);
            if !summary_cooling {
                let now_ms = started.elapsed().as_millis() as u64;
                if let Err(error) = refresh_summary(&app, &chat, now_ms).await {
                    last_summary_err = Some(Instant::now());
                    let _ = app.emit(EVENT_NOTE, error);
                } else {
                    last_summary_err = None;
                }
            }

            let forced = fire.swap(false, Ordering::Relaxed);
            let due = last_fire.map_or(true, |at| at.elapsed() >= interval);
            if !forced && !due {
                continue;
            }

            let state = app.state::<Live>();
            let mode = *lock(&state.mode);
            if mode == AssistantMode::Off {
                continue;
            }
            let mut active_chat = chat.clone();
            if active_chat.provider == "local" {
                let runtime = crate::models::detect_local_runtimes(&app).await;
                if let Some(url) = runtime.active_endpoint {
                    active_chat.local_endpoint = url;
                } else {
                    continue;
                }
            }
            let context = lock(&state.transcript).context(window);
            let allowed = lock(&state.gate).check(&context);
            if allowed.is_err() {
                continue;
            }
            last_fire = Some(Instant::now());

            let system = precompute::build_system_prompt(mode.system_prompt(), &meeting_context);

            let cancel = Arc::new(Notify::new());
            *lock(&state.precompute_cancel) = Some(Arc::clone(&cancel));

            let delta_app = app.clone();
            let result = crate::stream_completion_cancelable(
                &active_chat,
                &system,
                &context,
                Some(Arc::clone(&cancel)),
                move |delta| {
                    let _ = delta_app.emit(EVENT_ANSWER_DELTA, delta.to_string());
                },
            )
            .await;

            // Clear only if ours is still the active handle.
            {
                let mut guard = lock(&state.precompute_cancel);
                if guard.as_ref().is_some_and(|n| Arc::ptr_eq(n, &cancel)) {
                    *guard = None;
                }
            }

            match result {
                Ok(Some(reply)) => {
                    if let Some(text) = precompute::accept(&reply) {
                        *lock(&state.answer) = Some(Answer {
                            text: text.clone(),
                            at: Instant::now(),
                        });
                        let _ = app.emit(EVENT_ANSWER, AnswerPayload { text, age_ms: 0 });
                    }
                    let _ = app.emit(EVENT_ANSWER_DONE, ());
                }
                Ok(None) => {
                    // Cancelled in favor of a higher-priority Ask or mode change.
                    let _ = app.emit(EVENT_ANSWER_DONE, ());
                }
                Err(error) => {
                    let _ = app.emit(EVENT_ANSWER_DONE, ());
                    let _ = app.emit(EVENT_NOTE, error);
                }
            }
        }
    });
}

/// Collapses everything older than the live tail into ≤150 words, so the prompt stays the same
/// size whether the call is five minutes or four hours long.
async fn refresh_summary(app: &AppHandle, chat: &Settings, now_ms: u64) -> Result<(), String> {
    let batch = lock(&app.state::<Live>().transcript).needs_summary(now_ms);
    let Some(batch) = batch else { return Ok(()) };

    let mut message = String::new();
    if !batch.previous.is_empty() {
        message.push_str("Summary so far:\n");
        message.push_str(&batch.previous);
        message.push_str("\n\n");
    }
    message.push_str("New part of the call to fold in:\n");
    message.push_str(&batch.text);

    match crate::complete_with(chat, SUMMARY_SYSTEM, &message).await {
        Ok(summary) => {
            lock(&app.state::<Live>().transcript).apply_summary(now_ms, batch.through_ms, &summary);
            Ok(())
        }
        Err(error) => Err(format!("Couldn't summarize the call so far: {error}")),
    }
}

/// The ask box. An empty question re-runs the precompute prompt instead.
pub async fn ask(app: AppHandle, question: String) -> Result<(), String> {
    let question = question.trim().to_string();

    if question.is_empty() {
        let state = app.state::<Live>();
        let session = lock(&state.session);
        let Some(session) = session.as_ref() else {
            return Err("Start a session first.".to_string());
        };
        cancel_inflight_precompute(&state);
        lock(&state.gate).reset();
        session.fire.store(true, Ordering::Relaxed);
        return Ok(());
    }

    let state = app.state::<Live>();
    // Abort any background precompute call immediately so the local GPU serves the user's Ask.
    cancel_inflight_precompute(&state);

    let live_settings = settings::load_live(&app)?.normalized();
    let mut chat = live_settings.resolve_provider(&settings::load(&app)?.normalized());
    if chat.provider == "local" {
        let runtime = crate::models::detect_local_runtimes(&app).await;
        if let Some(url) = runtime.active_endpoint {
            chat.local_endpoint = url;
        } else {
            let (url, _) = crate::ensure_local_llm_ready(&app).await?;
            chat.local_endpoint = url;
        }
    }

    let context = lock(&state.transcript).context(live_settings.context_secs);
    let retrieved = precompute::retrieve_context(
        &live_settings.meeting_context,
        &format!("{question}\n{context}"),
        precompute::MAX_PINNED_CONTEXT_CHARS,
    );
    let system = precompute::build_system_prompt(precompute::ASK_SYSTEM, &retrieved);
    let message = precompute::ask_user_message(&context, &question);

    let streaming = app.clone();
    let answer = crate::stream_completion(&chat, &system, &message, move |delta| {
        let _ = streaming.emit(EVENT_DELTA, delta.to_string());
    })
    .await?;

    let t_ms = lock(&state.session)
        .as_ref()
        .map(|session| session.started.elapsed().as_millis() as u64)
        .unwrap_or(0);

    lock(&state.asks).push(QaPair {
        t_ms,
        question,
        answer: answer.clone(),
    });
    // Keep the Ask answer visible in the Ready-to-say pane after streaming finishes.
    *lock(&state.answer) = Some(Answer {
        text: answer.clone(),
        at: Instant::now(),
    });
    let _ = app.emit(
        EVENT_ANSWER,
        AnswerPayload {
            text: answer,
            age_ms: 0,
        },
    );
    Ok(())
}

fn optional(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_consent_notice_is_the_exact_wording() {
        assert_eq!(CONSENT_NOTICE, "Recording this call. Make sure you have consent.");
    }

    #[test]
    fn the_hotkeys_are_the_ones_from_the_spec() {
        assert_eq!(HOTKEY_TOGGLE, "CmdOrCtrl+Shift+L");
        assert_eq!(HOTKEY_ASK, "CmdOrCtrl+Shift+A");
    }

    #[test]
    fn a_blank_device_name_means_the_system_default() {
        assert_eq!(optional("  "), None);
        assert_eq!(optional(""), None);
        assert_eq!(
            optional(" MacBook Air Microphone "),
            Some("MacBook Air Microphone".to_string())
        );
    }
}
