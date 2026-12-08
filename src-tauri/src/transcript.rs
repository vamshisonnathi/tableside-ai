//! Rolling two-speaker transcript: final utterances, the live interim per speaker, and a
//! rolling summary that keeps the prompt a constant size however long the call runs.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Utterances older than this are eligible for the rolling summary; the rest stay verbatim.
/// Matches the maximum `contextSecs` slider (180s) so lines inside the context window are not pruned early.
pub const SUMMARY_TAIL_SECS: u64 = 180;
/// How often the summary is refreshed.
pub const SUMMARY_EVERY: Duration = Duration::from_secs(5 * 60);
/// The prompt asks for this; we enforce it so a chatty model can't inflate every later request.
pub const SUMMARY_MAX_WORDS: usize = 150;
/// Finals are dropped past this even if summarizing never succeeded.
pub const RETENTION_SECS: u64 = 4 * 60 * 60;

pub const SUMMARY_SYSTEM: &str = "You are keeping notes on a live call. Rewrite what you are given \
as a factual summary of the call so far in 150 words or fewer: decisions, numbers, names, open \
questions, and anything either speaker agreed to do. Plain prose, no bullets, no preamble. If you \
are given an earlier summary, fold it into the new one rather than repeating it.";

/// Which stream an utterance came from. Never inferred by diarization: the mic is "You" and the
/// system loopback is "Them", so the label is exact by construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Speaker {
    You,
    Them,
}

impl Speaker {
    pub fn label(self) -> &'static str {
        match self {
            Speaker::You => "You",
            Speaker::Them => "Them",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptEvent {
    /// Milliseconds since the session started.
    pub t_ms: u64,
    pub speaker: Speaker,
    /// Optional voice-diarized or user-renamed label (e.g. `"Speaker 2"`, `"Alex"`).
    /// Falls back to `speaker.label()` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_label: Option<String>,
    pub text: String,
    pub is_final: bool,
}

impl TranscriptEvent {
    pub fn display_speaker(&self) -> &str {
        self.speaker_label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.speaker.label())
    }
}

/// What the LLM needs to refresh the rolling summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryBatch {
    /// The summary being replaced, so the model can fold it in instead of losing it.
    pub previous: String,
    /// The finals about to be collapsed, already formatted as `[You] …` / `[Them] …`.
    pub text: String,
    /// Finals before this timestamp are dropped once the summary comes back.
    pub through_ms: u64,
}

#[derive(Debug, Default)]
pub struct Transcript {
    finals: Vec<TranscriptEvent>,
    interim_you: String,
    interim_them: String,
    summary: String,
    started_ms: Option<u64>,
    last_summary_ms: Option<u64>,
    latest_ms: u64,
}

impl Transcript {
    pub fn push(&mut self, event: TranscriptEvent) {
        self.started_ms.get_or_insert(event.t_ms);
        self.latest_ms = self.latest_ms.max(event.t_ms);

        if !event.is_final {
            *self.interim_mut(event.speaker) = event.text;
            return;
        }

        // A final supersedes whatever interim was showing for that speaker.
        self.interim_mut(event.speaker).clear();
        if event.text.trim().is_empty() {
            return;
        }
        self.finals.push(event);
        self.prune();
    }

    pub fn interim(&self, speaker: Speaker) -> &str {
        match speaker {
            Speaker::You => &self.interim_you,
            Speaker::Them => &self.interim_them,
        }
    }

    /// The finals still held verbatim, for the overlay's transcript pane.
    pub fn finals(&self) -> &[TranscriptEvent] {
        &self.finals
    }

    /// Read by the tests; the overlay shows the live tail, not the summary.
    #[cfg(test)]
    pub fn summary(&self) -> &str {
        &self.summary
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.finals.is_empty() && self.summary.is_empty()
    }

    /// The last `window_secs` of final speech, relative to the newest utterance, formatted as
    /// `[You] …` / `[Them] …`. Consecutive turns from one speaker fold into one line.
    pub fn recent(&self, window_secs: u64) -> String {
        let floor = self.latest_ms.saturating_sub(window_secs.saturating_mul(1000));
        format_lines(self.finals.iter().filter(|event| event.t_ms >= floor))
    }

    /// The full user message for an answer: the rolling summary plus the live tail.
    pub fn context(&self, window_secs: u64) -> String {
        let recent = self.recent(window_secs);
        let mut out = String::new();

        if !self.summary.is_empty() {
            out.push_str("Earlier in the call:\n");
            out.push_str(&self.summary);
            out.push_str("\n\n");
        }

        out.push_str(&format!("Last {window_secs}s of the call:\n"));
        if recent.is_empty() {
            out.push_str("(nothing said yet)");
        } else {
            out.push_str(&recent);
        }
        out
    }

    /// `Some` when five minutes have passed since the last summary and there is speech old
    /// enough to collapse. Nothing is mutated, so a failed LLM call simply retries next tick.
    pub fn needs_summary(&self, now_ms: u64) -> Option<SummaryBatch> {
        let since = self.last_summary_ms.or(self.started_ms)?;
        if now_ms.saturating_sub(since) < SUMMARY_EVERY.as_secs().saturating_mul(1000) {
            return None;
        }

        let through_ms = now_ms.saturating_sub(SUMMARY_TAIL_SECS.saturating_mul(1000));
        let text = format_lines(self.finals.iter().filter(|event| event.t_ms < through_ms));
        if text.is_empty() {
            return None;
        }

        Some(SummaryBatch {
            previous: self.summary.clone(),
            text,
            through_ms,
        })
    }

    /// Replaces the summary and drops the finals it covers, so memory and prompt size stay flat.
    pub fn apply_summary(&mut self, now_ms: u64, through_ms: u64, summary: &str) {
        let summary = summary.trim();
        if !summary.is_empty() {
            self.summary = clamp_words(summary, SUMMARY_MAX_WORDS);
            self.finals.retain(|event| event.t_ms >= through_ms);
        }
        self.last_summary_ms = Some(now_ms);
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn rename_speaker(&mut self, from: &str, to: &str) {
        let from = from.trim();
        let to = to.trim();
        if from.is_empty() || to.is_empty() {
            return;
        }
        for event in &mut self.finals {
            if event.display_speaker() == from {
                event.speaker_label = Some(to.to_string());
            }
        }
    }

    /// Markdown for the Export button.
    pub fn export_markdown(&self) -> String {
        let mut out = String::from("## Transcript\n\n");
        if !self.summary.is_empty() {
            out.push_str("**Earlier in the call:** ");
            out.push_str(&self.summary);
            out.push_str("\n\n");
        }
        for event in &self.finals {
            out.push_str(&format!(
                "- `{}` **{}:** {}\n",
                stamp(event.t_ms),
                event.display_speaker(),
                event.text.trim()
            ));
        }
        out
    }

    /// Parses an exported markdown or plain-text transcript back into the rolling buffer.
    pub fn import_markdown(&mut self, raw: &str) -> usize {
        self.clear();
        let mut fallback_ms = 0_u64;
        let mut count = 0_usize;

        for raw_line in raw.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if trimmed == "## Questions asked" || trimmed == "## Copilot Q&A" {
                break;
            }
            if trimmed.starts_with("**Earlier in the call:**") {
                continue;
            }

            let parsed = parse_markdown_turn(trimmed).or_else(|| {
                parse_plain_turn(trimmed).map(|(spk, txt)| {
                    let t_ms = fallback_ms;
                    fallback_ms = fallback_ms.saturating_add(5_000);
                    (t_ms, spk, txt)
                })
            });

            let (t_ms, speaker_label, text) = match parsed {
                Some(entry) => entry,
                None => {
                    let t_ms = fallback_ms;
                    fallback_ms = fallback_ms.saturating_add(5_000);
                    (t_ms, "Notes".to_string(), trimmed.to_string())
                }
            };

            if text.is_empty() {
                continue;
            }
            let lane = if speaker_label.to_ascii_lowercase().starts_with("them") {
                Speaker::Them
            } else {
                Speaker::You
            };
            self.push(TranscriptEvent {
                t_ms,
                speaker: lane,
                speaker_label: Some(speaker_label),
                text,
                is_final: true,
            });
            count += 1;
        }
        count
    }

    fn interim_mut(&mut self, speaker: Speaker) -> &mut String {
        match speaker {
            Speaker::You => &mut self.interim_you,
            Speaker::Them => &mut self.interim_them,
        }
    }

    fn prune(&mut self) {
        let floor = self.latest_ms.saturating_sub(RETENTION_SECS.saturating_mul(1000));
        self.finals.retain(|event| event.t_ms >= floor);
    }
}

fn format_lines<'a>(events: impl Iterator<Item = &'a TranscriptEvent>) -> String {
    let mut lines: Vec<(String, String)> = Vec::new();

    for event in events {
        let text = event.text.trim();
        if text.is_empty() {
            continue;
        }
        let label = event.display_speaker();
        match lines.last_mut() {
            Some((speaker, line)) if speaker == label => {
                line.push(' ');
                line.push_str(text);
            }
            _ => lines.push((label.to_string(), text.to_string())),
        }
    }

    lines
        .into_iter()
        .map(|(speaker, text)| format!("[{speaker}] {text}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn clamp_words(text: &str, max: usize) -> String {
    let mut words = text.split_whitespace();
    let kept: Vec<&str> = words.by_ref().take(max).collect();
    let mut out = kept.join(" ");
    if words.next().is_some() {
        out.push('\u{2026}');
    }
    out
}

fn stamp(t_ms: u64) -> String {
    let total = t_ms / 1000;
    format!("{:02}:{:02}", total / 60, total % 60)
}

fn parse_stamp(raw: &str) -> Option<u64> {
    let clean = raw.trim().trim_matches(|c| c == '`' || c == '[' || c == ']');
    let (mins, secs) = clean.split_once(':')?;
    let m: u64 = mins.parse().ok()?;
    let s: u64 = secs.parse().ok()?;
    Some((m * 60 + s) * 1000)
}

fn parse_markdown_turn(line: &str) -> Option<(u64, String, String)> {
    let rest = line.strip_prefix("- ")?.trim_start();
    let (stamp_tok, after_stamp) = rest.split_once("**")?;
    let t_ms = parse_stamp(stamp_tok)?;
    let (raw_speaker, text) = after_stamp.split_once("**")?;
    let speaker = raw_speaker.trim().trim_end_matches(':').trim();
    if speaker.is_empty() {
        return None;
    }
    Some((t_ms, speaker.to_string(), text.trim().to_string()))
}

fn parse_plain_turn(line: &str) -> Option<(String, String)> {
    let (left, right) = line.split_once(':')?;
    let speaker = left.trim();
    let text = right.trim();
    if speaker.is_empty() || speaker.len() > 28 || text.is_empty() {
        return None;
    }
    if speaker.chars().all(|c| c.is_alphanumeric() || " _.-".contains(c)) {
        Some((speaker.to_string(), text.to_string()))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn final_at(t_ms: u64, speaker: Speaker, text: &str) -> TranscriptEvent {
        TranscriptEvent {
            t_ms,
            speaker,
            speaker_label: None,
            text: text.to_string(),
            is_final: true,
        }
    }

    fn interim_at(t_ms: u64, speaker: Speaker, text: &str) -> TranscriptEvent {
        TranscriptEvent {
            is_final: false,
            ..final_at(t_ms, speaker, text)
        }
    }

    fn filled() -> Transcript {
        let mut transcript = Transcript::default();
        transcript.push(final_at(0, Speaker::Them, "so what's your availability"));
        transcript.push(final_at(30_000, Speaker::You, "most of next week"));
        transcript.push(final_at(95_000, Speaker::Them, "can you start on the fourth"));
        transcript.push(final_at(100_000, Speaker::You, "yes"));
        transcript
    }

    #[test]
    fn import_markdown_round_trips_exported_turns() {
        let mut original = filled();
        original.rename_speaker("Them", "Interviewer");
        let md = original.export_markdown();

        let mut reimported = Transcript::default();
        let count = reimported.import_markdown(&md);
        assert_eq!(count, 4);
        assert_eq!(reimported.finals()[0].display_speaker(), "Interviewer");
        assert_eq!(reimported.finals()[1].t_ms, 30_000);
        assert_eq!(reimported.finals()[3].text, "yes");
    }

    #[test]
    fn recent_slices_the_window_relative_to_the_newest_utterance() {
        let transcript = filled();
        let window = transcript.recent(90);
        assert!(window.contains("start on the fourth"), "{window}");
        assert!(window.contains("[You] yes"), "{window}");
        assert!(
            !window.contains("availability"),
            "0ms is 100s old, outside a 90s window: {window}"
        );
    }

    #[test]
    fn recent_window_of_zero_keeps_only_the_newest_moment() {
        let transcript = filled();
        assert_eq!(transcript.recent(0), "[You] yes");
    }

    #[test]
    fn recent_window_wider_than_the_call_keeps_everything() {
        let transcript = filled();
        let window = transcript.recent(3600);
        assert_eq!(window.lines().count(), 4);
        assert!(window.starts_with("[Them] so what's your availability"), "{window}");
    }

    #[test]
    fn recent_labels_each_speaker_and_folds_consecutive_turns() {
        let mut transcript = Transcript::default();
        transcript.push(final_at(0, Speaker::Them, "hello"));
        transcript.push(final_at(1_000, Speaker::Them, "are you there"));
        transcript.push(final_at(2_000, Speaker::You, "i am"));

        assert_eq!(transcript.recent(60), "[Them] hello are you there\n[You] i am");
    }

    #[test]
    fn interims_are_held_per_speaker_and_cleared_by_a_final() {
        let mut transcript = Transcript::default();
        transcript.push(interim_at(100, Speaker::You, "i thi"));
        transcript.push(interim_at(120, Speaker::Them, "and so"));
        assert_eq!(transcript.interim(Speaker::You), "i thi");
        assert_eq!(transcript.interim(Speaker::Them), "and so");

        transcript.push(final_at(200, Speaker::You, "i think so"));
        assert_eq!(transcript.interim(Speaker::You), "");
        assert_eq!(transcript.interim(Speaker::Them), "and so");
        assert_eq!(transcript.recent(60), "[You] i think so");
    }

    #[test]
    fn empty_finals_are_not_stored() {
        let mut transcript = Transcript::default();
        transcript.push(final_at(0, Speaker::You, "   "));
        assert_eq!(transcript.recent(60), "");
    }

    #[test]
    fn summary_is_not_due_before_five_minutes() {
        let transcript = filled();
        assert_eq!(transcript.needs_summary(299_000), None);
    }

    #[test]
    fn summary_is_due_after_five_minutes_and_covers_only_old_speech() {
        let transcript = filled();
        let batch = transcript
            .needs_summary(300_000)
            .expect("five minutes in, with speech older than the 180s tail");

        assert_eq!(batch.through_ms, 120_000);
        assert!(batch.text.contains("availability"), "{}", batch.text);
        assert!(batch.text.contains("[You] yes"), "{}", batch.text);
        assert_eq!(batch.previous, "");
    }

    #[test]
    fn summary_is_not_due_when_everything_is_inside_the_tail() {
        let mut transcript = Transcript::default();
        transcript.push(final_at(0, Speaker::Them, "hello"));
        transcript.push(final_at(299_000, Speaker::You, "still talking"));
        // Due on the clock, but at 300s the cutoff is 120s and only the 0ms line is older,
        // so there is something to collapse.
        assert!(transcript.needs_summary(300_000).is_some());
        // With nothing older than the cutoff there is nothing to do.
        let mut fresh = Transcript::default();
        fresh.push(final_at(295_000, Speaker::You, "just arrived"));
        assert_eq!(fresh.needs_summary(300_000), None);
    }

    #[test]
    fn applying_a_summary_drops_what_it_covers_and_resets_the_clock() {
        let mut transcript = filled();
        let batch = transcript.needs_summary(300_000).unwrap();
        transcript.apply_summary(300_000, batch.through_ms, "  They asked about availability.  ");

        assert_eq!(transcript.summary(), "They asked about availability.");
        assert_eq!(transcript.recent(3600), "");
        assert_eq!(transcript.needs_summary(400_000), None);
        assert!(transcript.needs_summary(600_000).is_none(), "nothing left to collapse");
    }

    #[test]
    fn a_failed_summary_call_leaves_the_transcript_alone() {
        let mut transcript = filled();
        let batch = transcript.needs_summary(300_000).unwrap();
        // Empty reply: keep the finals, but don't retry on every single tick.
        transcript.apply_summary(300_000, batch.through_ms, "");
        assert_eq!(transcript.summary(), "");
        assert!(transcript.recent(3600).contains("availability"));
        assert_eq!(transcript.needs_summary(301_000), None);
        assert!(transcript.needs_summary(600_000).is_some());
    }

    #[test]
    fn a_long_summary_is_clamped_to_150_words() {
        let mut transcript = filled();
        let batch = transcript.needs_summary(300_000).unwrap();
        let chatty = (0..400).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
        transcript.apply_summary(300_000, batch.through_ms, &chatty);

        let words = transcript.summary().split_whitespace().count();
        assert_eq!(words, SUMMARY_MAX_WORDS);
        assert!(transcript.summary().ends_with('\u{2026}'));
    }

    #[test]
    fn context_carries_the_summary_and_the_tail() {
        let mut transcript = filled();
        let batch = transcript.needs_summary(300_000).unwrap();
        transcript.apply_summary(300_000, batch.through_ms, "They want a start date.");
        transcript.push(final_at(310_000, Speaker::Them, "so the fourth then"));

        let context = transcript.context(90);
        assert!(context.contains("They want a start date."), "{context}");
        assert!(context.contains("Last 90s of the call:"), "{context}");
        assert!(context.contains("[Them] so the fourth then"), "{context}");
    }

    #[test]
    fn context_says_so_when_nothing_has_been_said() {
        let transcript = Transcript::default();
        assert!(transcript.context(90).contains("(nothing said yet)"));
    }

    #[test]
    fn retention_drops_finals_past_four_hours() {
        let mut transcript = Transcript::default();
        transcript.push(final_at(0, Speaker::You, "first thing"));
        transcript.push(final_at(RETENTION_SECS * 1000 + 1_000, Speaker::Them, "much later"));

        let all = transcript.recent(u64::MAX / 2000);
        assert!(!all.contains("first thing"), "{all}");
        assert!(all.contains("much later"), "{all}");
    }

    #[test]
    fn speaker_labels_and_json_are_stable() {
        assert_eq!(Speaker::You.label(), "You");
        assert_eq!(Speaker::Them.label(), "Them");

        let event = final_at(1_500, Speaker::Them, "hi");
        let json = serde_json::to_value(&event).unwrap();
        assert_eq!(json["tMs"], 1_500);
        assert_eq!(json["speaker"], "them");
        assert_eq!(json["isFinal"], true);
        let back: TranscriptEvent = serde_json::from_value(json).unwrap();
        assert_eq!(back, event);
    }

    #[test]
    fn export_lists_every_final_with_a_timestamp() {
        let markdown = filled().export_markdown();
        assert!(markdown.contains("`00:00` **Them:** so what's your availability"), "{markdown}");
        assert!(markdown.contains("`01:40` **You:** yes"), "{markdown}");
    }

    #[test]
    fn clear_empties_the_session() {
        let mut transcript = filled();
        transcript.clear();
        assert!(transcript.is_empty());
        assert_eq!(transcript.recent(3600), "");
    }

    #[test]
    fn rename_speaker_updates_existing_turns() {
        let mut transcript = Transcript::default();
        transcript.push(TranscriptEvent {
            t_ms: 100,
            speaker: Speaker::You,
            speaker_label: Some("Speaker 2".into()),
            text: "what is our timeline?".into(),
            is_final: true,
        });
        transcript.rename_speaker("Speaker 2", "Alex");
        let recent = transcript.recent(60);
        assert!(recent.contains("[Alex] what is our timeline?"), "{recent}");
    }
}
