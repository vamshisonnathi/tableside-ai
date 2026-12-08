export const DEFAULT_FIX_PROMPT =
  "Fix spelling, grammar, punctuation, and awkward phrasing while preserving meaning, tone, formatting, and line breaks. Output only the corrected text without explanations or surrounding quotes.";

export const DEFAULT_POLISH_PROMPT =
  "Improve clarity, conciseness, and flow while keeping the original intent, facts, and formatting intact. Output only the improved text with no commentary or surrounding quotes.";

export const PRECOMPUTE_ANSWER_SYSTEM =
  "You are assisting the user during a live call. From the transcript, identify what was most recently asked of or directed at the user, then give the answer or talking points they need. Be specific and brief: 3 bullets max, under 60 words total. If nothing needs a response, reply exactly NOTHING_PENDING.";

export const PRECOMPUTE_QUESTIONS_SYSTEM =
  "You are assisting the user during a live call. From the transcript and meeting context, suggest 2 to 3 sharp, specific follow-up questions the user should ask next to uncover gaps, verify claims, or move the conversation forward. Be specific and brief: 3 bullets max, under 60 words total. If the conversation has just started and has nothing to build on yet, reply exactly NOTHING_PENDING.";

export const PRECOMPUTE_BOTH_SYSTEM =
  "You are assisting the user during a live call. Give 1-2 brief talking points if anything was directed at the user, plus 1 sharp follow-up question they can ask next. Under 65 words total, bullet points only. If nothing is actionable yet, reply exactly NOTHING_PENDING.";

export const ACTION_ANSWER_SYSTEM =
  "You are assisting the user during a live call. Based on the transcript and meeting context, give the user clear talking points or a direct answer they can say right now. 3 bullets max, under 70 words, no preamble.";

export const ACTION_QUESTIONS_SYSTEM =
  "You are assisting the user during a live call. Based on the transcript and meeting context, give the user 3 smart, specific questions they can ask the other speaker(s) right now to clarify gaps, probe deeper, or move the conversation forward. 3 bullets max, under 70 words, no preamble.";

export const RECAP_SYSTEM =
  "You are keeping live notes on a call. Summarize the conversation so far into crisp bullets: Key points discussed, Decisions, and Open action items. Under 100 words, no preamble.";

export const ASK_SYSTEM =
  "You are assisting the user during a live call. Answer the user's question using the call transcript and meeting context. Be specific and brief: under 80 words, no preamble.";

export interface TranscriptLine {
  tMs: number;
  speaker: string;
  lane: "You" | "Them";
  text: string;
}

export interface QaPair {
  tMs: number;
  question: string;
  answer: string;
}

export interface CallPrep {
  callGoal: string;
  theirExpectations: string;
  referenceDocs: string;
}

export function composeMeetingContext(prep: CallPrep, legacyContext = ""): string {
  const parts: string[] = [];
  if (prep.callGoal.trim()) {
    parts.push(`Call Topic & Goal:\n${prep.callGoal.trim()}`);
  }
  if (prep.theirExpectations.trim()) {
    parts.push(`Who They Are & Their Expectations:\n${prep.theirExpectations.trim()}`);
  }
  if (prep.referenceDocs.trim()) {
    parts.push(`Reference Docs & Background:\n${prep.referenceDocs.trim()}`);
  }
  if (parts.length === 0 && legacyContext.trim()) {
    return legacyContext.trim();
  }
  return parts.join("\n\n");
}

const MAX_PINNED_CONTEXT_CHARS = 1_500;

export function buildSystemPrompt(base: string, meetingContext: string): string {
  const trimmed = meetingContext.trim();
  if (!trimmed) return base;
  const pinned =
    trimmed.length > MAX_PINNED_CONTEXT_CHARS
      ? trimmed.slice(0, MAX_PINNED_CONTEXT_CHARS)
      : trimmed;
  return `${base}\n\nBackground & meeting context:\n${pinned}`;
}

export function retrieveContext(meetingContext: string, query: string, maxChars = 1200): string {
  const trimmed = meetingContext.trim();
  if (!trimmed || trimmed.length <= maxChars) return trimmed;
  const terms = query
    .toLowerCase()
    .split(/\s+/)
    .map((w) => w.replace(/[^a-z0-9]/g, ""))
    .filter((w) => w.length >= 3);
  const paragraphs = trimmed
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (paragraphs.length <= 1 || terms.length === 0) {
    return trimmed.slice(0, maxChars);
  }
  const ranked = paragraphs
    .map((para, idx) => {
      const lower = para.toLowerCase();
      const hits = terms.filter((t) => lower.includes(t)).length;
      return { hits, idx, para };
    })
    .sort((a, b) => b.hits - a.hits || a.idx - b.idx);

  const selected: { idx: number; para: string }[] = [];
  let used = 0;
  for (const item of ranked) {
    if (used > 0 && used + item.para.length + 2 > maxChars) continue;
    if (used === 0 && item.para.length > maxChars) {
      selected.push({ idx: item.idx, para: item.para.slice(0, maxChars) });
      break;
    }
    used += (used > 0 ? 2 : 0) + item.para.length;
    selected.push({ idx: item.idx, para: item.para });
  }
  return selected
    .sort((a, b) => a.idx - b.idx)
    .map((item) => item.para)
    .join("\n\n");
}

export function formatTranscript(lines: TranscriptLine[], maxTurns = 30, maxChars = 6000): string {
  const recent = lines.slice(-maxTurns);
  if (recent.length === 0) return "(No speech captured yet.)";
  const out: string[] = [];
  let used = 0;
  for (let i = recent.length - 1; i >= 0; i--) {
    const formatted = `${recent[i].speaker}: ${recent[i].text}`;
    if (used > 0 && used + formatted.length + 1 > maxChars) break;
    used += (used > 0 ? 1 : 0) + formatted.length;
    out.push(formatted);
  }
  return out.reverse().join("\n");
}

export function cleanReply(raw: string): string {
  let text = raw.trim();
  if (text.startsWith("```")) {
    text = text.replace(/^```[a-zA-Z0-9_-]*\n?/, "").replace(/\n?```$/, "").trim();
  }
  text = text.replace(/^(here is|here's|fixed text|revised text|corrected text)\s*:\s*/i, "").trim();
  if (
    (text.startsWith('"') && text.endsWith('"')) ||
    (text.startsWith("'") && text.endsWith("'"))
  ) {
    text = text.slice(1, -1).trim();
  }
  return text;
}

export function exportMarkdown(lines: TranscriptLine[], asks: QaPair[]): string {
  const formatTime = (ms: number) => {
    const total = Math.floor(ms / 1000);
    const m = String(Math.floor(total / 60)).padStart(2, "0");
    const s = String(total % 60).padStart(2, "0");
    return `${m}:${s}`;
  };
  const body = lines.map((l) => `- [${formatTime(l.tMs)}] **${l.speaker}:** ${l.text}`).join("\n");
  const qa = asks.map((pair) => `### ${pair.question}\n\n${pair.answer}`).join("\n\n");
  return `# TableSide AI Meeting Notes\n\n## Transcript\n\n${body || "_No transcript recorded._"}\n${qa ? `\n## Copilot Q&A\n\n${qa}\n` : ""}`;
}

export function parseImportedTranscript(raw: string): TranscriptLine[] {
  const lines = raw.split(/\r?\n/);
  const parsed: TranscriptLine[] = [];
  let fallbackMs = 0;

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    if (trimmed === "## Copilot Q&A") break;

    // Match both Web "[01:23] **Speaker:**" and Desktop "`01:23` **Speaker:**"
    const mdMatch = trimmed.match(/^-\s*(?:\[(\d{2}):(\d{2})\]|`(\d{2}):(\d{2})`)\s*\*\*([^*:]+):?\*\*\s*(.+)$/);
    if (mdMatch) {
      const mins = Number(mdMatch[1] ?? mdMatch[3]);
      const secs = Number(mdMatch[2] ?? mdMatch[4]);
      const speaker = mdMatch[5].trim();
      const text = mdMatch[6].trim();
      const lane = speaker.toLowerCase().startsWith("them") ? "Them" : "You";
      parsed.push({ tMs: (mins * 60 + secs) * 1000, speaker, lane, text });
      continue;
    }

    // Match plain "Speaker: text" lines
    const plainMatch = trimmed.match(/^([A-Za-z][A-Za-z0-9 _.-]{0,24}):\s+(.+)$/);
    if (plainMatch) {
      const speaker = plainMatch[1].trim();
      const text = plainMatch[2].trim();
      const lane = speaker.toLowerCase().startsWith("them") ? "Them" : "You";
      parsed.push({ tMs: fallbackMs, speaker, lane, text });
      fallbackMs += 5000;
      continue;
    }

    parsed.push({ tMs: fallbackMs, speaker: "Notes", lane: "Them", text: trimmed });
    fallbackMs += 5000;
  }

  return parsed;
}
