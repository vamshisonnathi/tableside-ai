//! The precomputed answer: prompts, the skip gate, and the ask-history.
//!
//! The answer is produced on a timer so it is already rendered by the time the user looks at
//! the overlay. Nothing here does I/O, so every rule is unit-testable.

use serde::{Deserialize, Serialize};

use crate::transcript::{Speaker, TranscriptEvent};

pub const DEFAULT_MODE: &str = "off";
/// Keeps pinned meeting context small enough for fast 3B local model prefill.
pub const MAX_PINNED_CONTEXT_CHARS: usize = 1_500;

pub const PRECOMPUTE_SYSTEM: &str = "You are assisting the user during a live call. From the \
transcript, identify what was most recently asked of or directed at the user, then give the answer \
or talking points they need. Be specific and brief: 3 bullets max, under 60 words total. If nothing \
needs a response, reply exactly NOTHING_PENDING.";

pub const PRECOMPUTE_QUESTIONS_SYSTEM: &str = "You are assisting the user during a live call. From \
the transcript and meeting context, suggest 2 to 3 sharp, specific follow-up questions the user \
should ask next to uncover gaps, verify claims, or move the conversation forward. Be specific and \
brief: 3 bullets max, under 60 words total. If the conversation has just started and has nothing \
to build on yet, reply exactly NOTHING_PENDING.";

pub const PRECOMPUTE_BOTH_SYSTEM: &str = "You are assisting the user during a live call. Give 1-2 \
brief talking points if anything was directed at the user, plus 1 sharp follow-up question they \
can ask next. Under 65 words total, bullet points only. If nothing is actionable yet, reply \
exactly NOTHING_PENDING.";

pub const RECAP_SYSTEM: &str = "You are keeping live notes on a call. Summarize the conversation \
so far into crisp bullets: Key points discussed, Decisions, and Open action items. Under 100 words, \
no preamble.";

pub const ACTION_ANSWER_SYSTEM: &str = "You are assisting the user during a live call. Based on \
the transcript and meeting context, give the user clear talking points or a direct answer they can \
say right now. 3 bullets max, under 70 words, no preamble.";

pub const ACTION_QUESTIONS_SYSTEM: &str = "You are assisting the user during a live call. Based on \
the transcript and meeting context, give the user 3 smart, specific questions they can ask the \
other speaker(s) right now to clarify gaps, probe deeper, or move the conversation forward. \
3 bullets max, under 70 words, no preamble.";

pub const ASK_SYSTEM: &str = "You are assisting the user during a live call. Answer the user's \
question using the call transcript and meeting context. Be specific and brief: under 80 words, no preamble.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssistantMode {
    Off,
    Answer,
    Questions,
    Both,
}

impl AssistantMode {
    pub fn as_str(self) -> &'static str {
        match self {
            AssistantMode::Off => "off",
            AssistantMode::Answer => "answer",
            AssistantMode::Questions => "questions",
            AssistantMode::Both => "both",
        }
    }

    pub fn system_prompt(self) -> &'static str {
        match self {
            AssistantMode::Off | AssistantMode::Answer => PRECOMPUTE_SYSTEM,
            AssistantMode::Questions => PRECOMPUTE_QUESTIONS_SYSTEM,
            AssistantMode::Both => PRECOMPUTE_BOTH_SYSTEM,
        }
    }
}

pub fn parse_mode(raw: &str) -> AssistantMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => AssistantMode::Off,
        "questions" => AssistantMode::Questions,
        "both" => AssistantMode::Both,
        _ => AssistantMode::Answer,
    }
}

/// Builds an immutable system prompt prefix (instructions + pinned meeting context) so local
/// engines like `llama-server` (`cache_prompt: true`) can reuse the KV cache across turns.
pub fn build_system_prompt(base_system: &str, meeting_context: &str) -> String {
    let trimmed = meeting_context.trim();
    if trimmed.is_empty() {
        return base_system.to_string();
    }
    let pinned = clamp_chars(trimmed, MAX_PINNED_CONTEXT_CHARS);
    format!("{base_system}\n\nBackground & meeting context:\n{pinned}")
}

/// Picks the most relevant paragraphs from `meeting_context` for an Ask query using lightweight
/// token-overlap scoring, keeping prompt size small on 16 GB local laptops.
pub fn retrieve_context(meeting_context: &str, query: &str, max_chars: usize) -> String {
    let trimmed = meeting_context.trim();
    if trimmed.is_empty() || max_chars == 0 {
        return String::new();
    }
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }

    let query_terms: Vec<String> = query
        .split_whitespace()
        .map(normalize_term)
        .filter(|t| t.len() >= 3)
        .collect();

    let paragraphs: Vec<&str> = trimmed
        .split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();

    if paragraphs.len() <= 1 || query_terms.is_empty() {
        return clamp_chars(trimmed, max_chars);
    }

    let mut scored: Vec<(usize, usize, &str)> = paragraphs
        .iter()
        .enumerate()
        .map(|(idx, para)| {
            let lower = para.to_lowercase();
            let hits = query_terms
                .iter()
                .filter(|term| lower.contains(term.as_str()))
                .count();
            (hits, idx, *para)
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut chosen: Vec<(usize, &str)> = Vec::new();
    let mut used = 0usize;
    for (_, idx, para) in scored {
        let len = para.chars().count();
        if used > 0 && used + len + 2 > max_chars {
            continue;
        }
        chosen.push((idx, para));
        used += len + 2;
        if used >= max_chars {
            break;
        }
    }

    chosen.sort_by_key(|(idx, _)| *idx);
    let joined = chosen
        .into_iter()
        .map(|(_, para)| para)
        .collect::<Vec<_>>()
        .join("\n\n");
    clamp_chars(&joined, max_chars)
}

fn normalize_term(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn clamp_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let prefix: String = text.chars().take(max_chars).collect();
    format!("{}\u{2026}", prefix.trim_end())
}

/// The model's way of saying the call doesn't need anything right now.
pub const NOTHING_PENDING: &str = "NOTHING_PENDING";

/// Below this the window is small talk or a stray word; asking costs a request for nothing.
pub const MIN_WINDOW_WORDS: usize = 15;

pub const PRECOMPUTE_INTERVAL_MIN_SECS: u64 = 5;
pub const PRECOMPUTE_INTERVAL_MAX_SECS: u64 = 30;
pub const PRECOMPUTE_INTERVAL_DEFAULT_SECS: u64 = 10;

pub const CONTEXT_WINDOW_MIN_SECS: u64 = 30;
pub const CONTEXT_WINDOW_MAX_SECS: u64 = 180;
pub const CONTEXT_WINDOW_DEFAULT_SECS: u64 = 90;

/// How many question/answer pairs a session keeps.
pub const MAX_QA_PAIRS: usize = 20;

/// Why a scheduled fire didn't call the provider. Not an error: the previous answer stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Skip {
    /// Nobody has said enough yet.
    TooShort { words: usize },
    /// The window is identical to the one the last answer was built from.
    Unchanged,
}

impl std::fmt::Display for Skip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Skip::TooShort { words } => write!(
                f,
                "waiting for more of the call ({words} words so far, {MIN_WINDOW_WORDS} needed)"
            ),
            Skip::Unchanged => write!(f, "nothing new said since the last answer"),
        }
    }
}

/// Decides whether a fire is worth a request. One per session.
#[derive(Debug, Default)]
pub struct Gate {
    last_window: Option<String>,
}

impl Gate {
    /// `Ok` means call the provider; the window is then remembered as the last one asked about.
    pub fn check(&mut self, window: &str) -> Result<(), Skip> {
        let words = window.split_whitespace().count();
        if words < MIN_WINDOW_WORDS {
            return Err(Skip::TooShort { words });
        }
        if self.last_window.as_deref() == Some(window) {
            return Err(Skip::Unchanged);
        }
        self.last_window = Some(window.to_string());
        Ok(())
    }

    /// Lets the same window through once more: used when the user asks for a re-run by hand.
    pub fn reset(&mut self) {
        self.last_window = None;
    }
}

/// `None` when the model said there is nothing to answer, so the overlay keeps the older answer.
pub fn accept(reply: &str) -> Option<String> {
    let text = reply.trim();
    if text.is_empty() {
        return None;
    }
    // "reply exactly NOTHING_PENDING" — but models like to add a full stop.
    let bare = text.trim_end_matches(['.', '!', '\u{2026}']).trim();
    if bare.eq_ignore_ascii_case(NOTHING_PENDING) {
        return None;
    }
    Some(text.to_string())
}

/// A question aimed at the user: fire the loop now instead of waiting for the next tick.
pub fn is_question(event: &TranscriptEvent) -> bool {
    event.is_final
        && event.speaker == Speaker::Them
        && event.text.trim_end().ends_with('?')
}

/// Decides whether a new transcript event should wake the precompute loop immediately.
pub fn should_fast_trigger(event: &TranscriptEvent, mode: AssistantMode) -> bool {
    if is_question(event) {
        return true;
    }
    matches!(mode, AssistantMode::Questions)
        && event.is_final
        && event.speaker == Speaker::Them
        && event.text.split_whitespace().count() >= 8
}

pub fn ask_user_message(context: &str, question: &str) -> String {
    format!("{context}\n\nThe user asks: {}", question.trim())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QaPair {
    pub t_ms: u64,
    pub question: String,
    pub answer: String,
}

/// The last [`MAX_QA_PAIRS`] questions the user typed, exported with the transcript.
#[derive(Debug, Default)]
pub struct AskLog {
    pairs: Vec<QaPair>,
}

impl AskLog {
    pub fn push(&mut self, pair: QaPair) {
        self.pairs.push(pair);
        if self.pairs.len() > MAX_QA_PAIRS {
            let overflow = self.pairs.len() - MAX_QA_PAIRS;
            self.pairs.drain(..overflow);
        }
    }

    pub fn pairs(&self) -> &[QaPair] {
        &self.pairs
    }

    pub fn clear(&mut self) {
        self.pairs.clear();
    }

    pub fn export_markdown(&self) -> String {
        if self.pairs.is_empty() {
            return String::new();
        }
        let mut out = String::from("## Questions\n\n");
        for pair in &self.pairs {
            out.push_str(&format!("**Q:** {}\n\n**A:** {}\n\n", pair.question.trim(), pair.answer.trim()));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(words: usize) -> String {
        let body = (0..words).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ");
        format!("[Them] {body}")
    }

    #[test]
    fn the_system_prompt_is_the_one_from_the_spec() {
        assert!(PRECOMPUTE_SYSTEM.starts_with("You are assisting the user during a live call."));
        assert!(PRECOMPUTE_SYSTEM.ends_with("If nothing needs a response, reply exactly NOTHING_PENDING."));
        assert!(PRECOMPUTE_SYSTEM.contains("3 bullets max, under 60 words total"));
    }

    #[test]
    fn nothing_pending_is_dropped() {
        assert_eq!(accept("NOTHING_PENDING"), None);
        assert_eq!(accept("  NOTHING_PENDING  "), None);
        assert_eq!(accept("NOTHING_PENDING."), None);
        assert_eq!(accept("nothing_pending"), None);
        assert_eq!(accept(""), None);
        assert_eq!(accept("   "), None);
    }

    #[test]
    fn a_real_answer_survives_and_is_trimmed() {
        assert_eq!(
            accept("  - Say yes to the fourth.\n"),
            Some("- Say yes to the fourth.".to_string())
        );
    }

    #[test]
    fn an_answer_that_merely_mentions_the_token_is_kept() {
        let reply = "- If asked again, reply NOTHING_PENDING is not a real status.";
        assert_eq!(accept(reply), Some(reply.to_string()));
    }

    #[test]
    fn short_windows_are_skipped() {
        let mut gate = Gate::default();
        let short = window(MIN_WINDOW_WORDS - 2);
        assert_eq!(
            gate.check(&short),
            Err(Skip::TooShort { words: MIN_WINDOW_WORDS - 1 })
        );
    }

    #[test]
    fn an_unchanged_window_is_skipped_once_it_has_been_asked_about() {
        let mut gate = Gate::default();
        let text = window(20);
        assert_eq!(gate.check(&text), Ok(()));
        assert_eq!(gate.check(&text), Err(Skip::Unchanged));
        assert_eq!(gate.check(&text), Err(Skip::Unchanged));
    }

    #[test]
    fn new_speech_reopens_the_gate() {
        let mut gate = Gate::default();
        assert_eq!(gate.check(&window(20)), Ok(()));
        let mut grown = window(20);
        grown.push_str(" and one more thing");
        assert_eq!(gate.check(&grown), Ok(()));
    }

    #[test]
    fn a_skipped_window_is_not_remembered_as_asked() {
        let mut gate = Gate::default();
        let short = window(3);
        assert!(gate.check(&short).is_err());
        // Once it is long enough it must go through, not count as "unchanged".
        let text = window(20);
        assert_eq!(gate.check(&text), Ok(()));
    }

    #[test]
    fn reset_lets_the_same_window_through_for_a_manual_rerun() {
        let mut gate = Gate::default();
        let text = window(20);
        assert_eq!(gate.check(&text), Ok(()));
        assert_eq!(gate.check(&text), Err(Skip::Unchanged));
        gate.reset();
        assert_eq!(gate.check(&text), Ok(()));
    }

    #[test]
    fn skip_reasons_read_as_sentences() {
        assert!(Skip::Unchanged.to_string().contains("nothing new"));
        assert!(Skip::TooShort { words: 4 }.to_string().contains("4 words"));
    }

    #[test]
    fn only_a_final_question_from_them_fires_the_loop() {
        let question = TranscriptEvent {
            t_ms: 0,
            speaker: Speaker::Them,
            speaker_label: None,
            text: "can you start on the fourth?".into(),
            is_final: true,
        };
        assert!(is_question(&question));

        assert!(!is_question(&TranscriptEvent { is_final: false, ..question.clone() }));
        assert!(!is_question(&TranscriptEvent { speaker: Speaker::You, ..question.clone() }));
        assert!(!is_question(&TranscriptEvent {
            text: "sounds good".into(),
            ..question.clone()
        }));
        // Trailing whitespace from a streaming engine shouldn't hide the question mark.
        assert!(is_question(&TranscriptEvent { text: "and you?  ".into(), ..question }));
    }

    #[test]
    fn ask_appends_the_question_to_the_call_context() {
        let message = ask_user_message("[Them] what's the price", "  what did we quote last time? ");
        assert!(message.contains("[Them] what's the price"));
        assert!(message.ends_with("The user asks: what did we quote last time?"));
    }

    #[test]
    fn the_ask_log_keeps_the_last_twenty_pairs() {
        let mut log = AskLog::default();
        for i in 0..25 {
            log.push(QaPair {
                t_ms: i * 1000,
                question: format!("q{i}"),
                answer: format!("a{i}"),
            });
        }
        assert_eq!(log.pairs().len(), MAX_QA_PAIRS);
        assert_eq!(log.pairs()[0].question, "q5");
        assert_eq!(log.pairs()[MAX_QA_PAIRS - 1].question, "q24");
    }

    #[test]
    fn the_ask_log_exports_as_markdown() {
        let mut log = AskLog::default();
        assert_eq!(log.export_markdown(), "");
        log.push(QaPair {
            t_ms: 0,
            question: "what did we quote".into(),
            answer: "forty".into(),
        });
        let markdown = log.export_markdown();
        assert!(markdown.contains("**Q:** what did we quote"), "{markdown}");
        assert!(markdown.contains("**A:** forty"), "{markdown}");
    }

    #[test]
    fn the_sliders_have_sane_bounds() {
        assert!(PRECOMPUTE_INTERVAL_MIN_SECS < PRECOMPUTE_INTERVAL_DEFAULT_SECS);
        assert!(PRECOMPUTE_INTERVAL_DEFAULT_SECS < PRECOMPUTE_INTERVAL_MAX_SECS);
        assert!(CONTEXT_WINDOW_MIN_SECS < CONTEXT_WINDOW_DEFAULT_SECS);
        assert!(CONTEXT_WINDOW_DEFAULT_SECS < CONTEXT_WINDOW_MAX_SECS);
    }

    #[test]
    fn modes_and_context_retriever_work() {
        assert_eq!(parse_mode("questions"), AssistantMode::Questions);
        assert_eq!(parse_mode("both"), AssistantMode::Both);
        assert_eq!(parse_mode("unknown"), AssistantMode::Answer);

        let sys = build_system_prompt(PRECOMPUTE_QUESTIONS_SYSTEM, "Role: Staff Rust Engineer");
        assert!(sys.contains("follow-up questions"));
        assert!(sys.contains("Staff Rust Engineer"));

        let notes = "Alpha paragraph about Kubernetes.\n\nBeta paragraph about Rust audio capture.\n\nGamma paragraph about pricing.";
        let picked = retrieve_context(notes, "How does the Rust audio capture work?", 60);
        assert!(picked.contains("Rust audio capture"), "{picked}");
    }
}
