//! Turns a model reply into text that can be pasted straight back over a selection.

/// Words that mark a leading "Here is the corrected text:" style preamble.
const PREAMBLE_HINTS: [&str; 9] = [
    "correct", "fix", "revis", "rewrit", "here", "result", "output", "updat", "improv",
];

const QUOTE_PAIRS: [(char, char); 5] = [
    ('"', '"'),
    ('\'', '\''),
    ('\u{201c}', '\u{201d}'),
    ('\u{2018}', '\u{2019}'),
    ('\u{00ab}', '\u{00bb}'),
];

/// Strips code fences, chat preambles and wrapping quotes from a model reply.
pub fn clean(raw: &str) -> String {
    let mut text = raw.trim().to_string();
    text = strip_code_fence(&text);
    text = strip_preamble(&text);
    text = strip_wrapping_quotes(&text);
    text.trim_end().to_string()
}

fn strip_code_fence(text: &str) -> String {
    let trimmed = text.trim();
    if !trimmed.starts_with("```") {
        return trimmed.to_string();
    }

    let mut lines: Vec<&str> = trimmed.lines().collect();
    if lines.len() < 2 {
        return trimmed.to_string();
    }
    if !lines.last().map(|l| l.trim() == "```").unwrap_or(false) {
        // No closing fence: the reply is probably literal text that starts with backticks.
        return trimmed.to_string();
    }

    lines.remove(0);
    lines.pop();
    lines.join("\n").trim().to_string()
}

fn strip_preamble(text: &str) -> String {
    let (first_line, rest) = match text.split_once('\n') {
        Some((head, tail)) => (head, Some(tail)),
        None => (text, None),
    };

    let colon = first_line
        .char_indices()
        .take(80)
        .find(|(_, c)| *c == ':')
        .map(|(i, _)| i);

    let Some(colon) = colon else {
        return text.to_string();
    };

    let head = first_line[..colon].to_lowercase();
    let looks_like_preamble = head.split_whitespace().count() <= 10
        && !head.contains('.')
        && PREAMBLE_HINTS.iter().any(|hint| head.contains(hint));

    if !looks_like_preamble {
        return text.to_string();
    }

    let tail_of_line = first_line[colon + 1..].trim_start();
    match (tail_of_line.is_empty(), rest) {
        (true, Some(rest)) => rest.trim_start().to_string(),
        (true, None) => text.to_string(),
        (false, Some(rest)) => format!("{tail_of_line}\n{rest}"),
        (false, None) => tail_of_line.to_string(),
    }
}

fn strip_wrapping_quotes(text: &str) -> String {
    let mut current = text.trim().to_string();

    for _ in 0..2 {
        if current.chars().count() < 2 {
            break;
        }
        let first = current.chars().next().unwrap();
        let last = current.chars().last().unwrap();

        let Some(_) = QUOTE_PAIRS
            .iter()
            .find(|(open, close)| *open == first && *close == last)
        else {
            break;
        };

        let inner = &current[first.len_utf8()..current.len() - last.len_utf8()];
        // `"he said "hi""` is real quoting, not a wrapper: leave it alone.
        if first == last && inner.contains(last) {
            break;
        }
        current = inner.trim().to_string();
    }

    current
}

#[cfg(test)]
mod tests {
    use super::clean;

    #[test]
    fn leaves_plain_text_alone() {
        assert_eq!(clean("The meeting is at five."), "The meeting is at five.");
    }

    #[test]
    fn strips_straight_quotes() {
        assert_eq!(clean("\"The meeting is at five.\""), "The meeting is at five.");
    }

    #[test]
    fn strips_smart_quotes() {
        assert_eq!(
            clean("\u{201c}The meeting is at five.\u{201d}"),
            "The meeting is at five."
        );
    }

    #[test]
    fn strips_single_quotes_and_guillemets() {
        assert_eq!(clean("'hello there'"), "hello there");
        assert_eq!(clean("\u{00ab}hello there\u{00bb}"), "hello there");
    }

    #[test]
    fn keeps_inner_quotes() {
        assert_eq!(clean("He said \"hi\" twice."), "He said \"hi\" twice.");
    }

    #[test]
    fn keeps_apostrophes() {
        assert_eq!(clean("It's John's turn."), "It's John's turn.");
    }

    #[test]
    fn strips_preamble_on_its_own_line() {
        assert_eq!(
            clean("Here is the corrected text:\nThe meeting is at five."),
            "The meeting is at five."
        );
    }

    #[test]
    fn strips_inline_preamble() {
        assert_eq!(
            clean("Corrected: The meeting is at five."),
            "The meeting is at five."
        );
        assert_eq!(clean("Fixed text: hello world"), "hello world");
    }

    #[test]
    fn strips_preamble_then_quotes() {
        assert_eq!(
            clean("Here's the fixed version:\n\"The meeting is at five.\""),
            "The meeting is at five."
        );
    }

    #[test]
    fn keeps_a_real_label_that_is_not_a_preamble() {
        assert_eq!(clean("Note: bring the keys"), "Note: bring the keys");
        assert_eq!(clean("Dear Sir: hello"), "Dear Sir: hello");
    }

    #[test]
    fn strips_code_fences() {
        assert_eq!(clean("```\nThe meeting is at five.\n```"), "The meeting is at five.");
        assert_eq!(
            clean("```text\nThe meeting is at five.\n```"),
            "The meeting is at five."
        );
    }

    #[test]
    fn keeps_an_unclosed_fence_as_text() {
        assert_eq!(clean("```rust let x = 1;"), "```rust let x = 1;");
    }

    #[test]
    fn keeps_internal_line_breaks() {
        assert_eq!(clean("  line one\nline two  "), "line one\nline two");
    }

    #[test]
    fn empty_reply_stays_empty() {
        assert_eq!(clean("   \n  "), "");
    }
}
