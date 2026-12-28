"""Bilingual EN/HI/Hinglish intake normalization and English-only output enforcement."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_team.schemas import LanguageCode, TranslationMode

_FROZEN = ConfigDict(extra="forbid", frozen=True)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
_DEVANAGARI_LETTER_RE = re.compile(r"[\u0900-\u0963\u0970-\u097F]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_DOUBLE_QUOTED_RE = re.compile(r'"[^"\n]*"')
_SINGLE_QUOTED_RE = re.compile(r"(?<!\w)'[^'\n]*'(?!\w)")
_BLOCKQUOTE_LINE_RE = re.compile(r"(?m)^>.*$")
_MULTISPACE_RE = re.compile(r"[ \t]+")

# Unambiguous Romanized Hindi (Hinglish) markers — excludes plain English words like "is"/"me"/"do".
_HINGLISH_MARKERS: frozenset[str] = frozenset(
    {
        "mujhe", "mujhko", "mera", "meri", "mere", "tum", "tumhe", "tumhara", "tumhari",
        "aap", "aapko", "aapka", "aapki", "hum", "hume", "hamara", "hamari",
        "karna", "karo", "karke", "kijiye", "karnaa", "karta", "karti", "karte", "kiya", "kiye",
        "banao", "banado", "bana", "banake", "banani", "banana", "banaye", "banaiye",
        "batao", "batado", "bataiye", "samjhao", "samjho", "likho", "likhdo", "dikhao",
        "nahi", "nhi", "kya", "kyun", "kyu", "kaise", "kaun", "kab", "kahan", "kaha",
        "bahut", "bohot", "saara", "sara", "sab", "sabhi", "har", "kaam",
        "yeh", "woh", "mein", "aur", "lekin", "magar", "kyunki", "taaki", "agar",
        "abhi", "phir", "fir", "chahiye", "chaiye", "dena", "dijiye", "dedo",
        "kripya", "kripaya", "shuru", "khatam", "madad", "jankari", "suraksha",
        "jaanch", "pariksha", "parikshan", "yojana", "dastavez", "bhejo", "rakho",
        "bina", "saath", "liye", "wala", "wali", "wale", "achha", "accha", "acha",
        "sahi", "galat", "paas", "raha", "rahi", "rahe", "gaya", "gayi", "gaye",
        "hoga", "hogi", "honge", "hai", "hain", "toh", "bhi", "sirf", "jaise",
        "aise", "waisa", "pehle", "baad", "chalo", "band", "chalu", "sudhar", "sudharo",
        "padho", "dhundo", "khojo", "nikalo", "bna", "kro", "btao", "smjhao",
        "karva", "karwao", "chalao", "kholo", "dekh", "dekho", "sun", "suno",
        "samay", "tariq", "tarika", "nateeja", "reporto", "prashna", "uttar",
    }
)

# Lexical Hindi (Devanagari) & Hinglish -> canonical English intent clues.
_LEXICAL_GLOSSARY: tuple[tuple[str, str], ...] = (
    ("कोड", "code"),
    ("कोडिंग", "coding"),
    ("बग", "bug"),
    ("त्रुटि", "error"),
    ("फ़िक्स", "fix"),
    ("फिक्स", "fix"),
    ("सुधार", "fix"),
    ("टेस्ट", "test"),
    ("परीक्षण", "testing"),
    ("जांच", "check"),
    ("जाँच", "check"),
    ("रिपोर्ट", "report"),
    ("डेटा", "data"),
    ("विश्लेषण", "analysis"),
    ("प्रोफ़ाइल", "profile"),
    ("प्रोफाइल", "profile"),
    ("चार्ट", "chart"),
    ("ईमेल", "email"),
    ("मेल", "email"),
    ("दस्तावेज़", "document"),
    ("दस्तावेज", "document"),
    ("सारांश", "summary"),
    ("रिसर्च", "research"),
    ("शोध", "research"),
    ("खोज", "search"),
    ("ढूंढ", "search"),
    ("ढूँढ", "search"),
    ("आर्किटेक्चर", "architecture"),
    ("डिज़ाइन", "design"),
    ("डिजाइन", "design"),
    ("योजना", "plan"),
    ("प्लान", "plan"),
    ("रणनीति", "strategy"),
    ("कार्य", "task"),
    ("काम", "work"),
    ("लक्ष्य", "goal"),
    ("शेड्यूल", "schedule"),
    ("सुरक्षा", "security"),
    ("ऑडिट", "audit"),
    ("समीक्षा", "review"),
    ("सीक्रेट", "secret"),
    ("पासवर्ड", "password"),
    ("एजेंट", "agent"),
    ("एजेंट्स", "agents"),
    ("टीम", "team"),
    ("पावरफुल", "powerful"),
    ("बनाओ", "build"),
    ("बना", "build"),
    ("लिखो", "write"),
    ("समझाओ", "explain"),
    ("सीख", "learn"),
    ("मेमोरी", "memory"),
    ("याद", "memory"),
    ("फ़ाइल", "file"),
    ("फाइल", "file"),
    ("डेटाबेस", "database"),
    ("एसक्यूएल", "sql"),
    ("सीएसवी", "csv"),
    ("प्रोडक्ट", "product"),
    ("वेबसाइट", "website"),
    ("ऐप", "app"),
    ("एपीआई", "api"),
    ("नियम", "rules"),
    ("प्रस्ताव", "proposal"),
    ("अंग्रेजी", "english"),
    ("इंग्लिश", "english"),
    ("बदलाव", "change"),
    ("चेंजलॉग", "changelog"),
    ("मीटिंग", "meeting"),
    ("ब्रीफ", "brief"),
    ("mujhe", "I need"),
    ("banao", "build"),
    ("banado", "build"),
    ("banake", "build"),
    ("likho", "write"),
    ("samjhao", "explain"),
    ("batao", "explain"),
    ("dikhao", "show"),
    ("dhundo", "search"),
    ("khojo", "search"),
    ("jaanch", "check"),
    ("suraksha", "security"),
    ("yojana", "plan"),
    ("dastavez", "document"),
    ("kaam", "work"),
    ("sudharo", "fix"),
    ("padho", "read"),
    ("chalao", "run"),
    ("bhejo", "draft/send"),
    ("yaad", "memory"),
    ("jankari", "information"),
    ("madad", "help"),
)

IntentName = Literal[
    "coding",
    "research",
    "architecture",
    "data",
    "writing",
    "ops",
    "qa_security",
    "planning",
    "general",
]

_INTENT_KEYWORDS: tuple[tuple[IntentName, tuple[str, ...]], ...] = (
    (
        "qa_security",
        (
            "security", "audit", "secret", "vulnerability", "injection", "rubric", "qa",
            "compliance", "review", "risk", "threat", "redact", "password", "token", "leak",
            "suraksha", "सुरक्षा", "ऑडिट", "समीक्षा", "सीक्रेट", "पासवर्ड", "जांच", "जाँच",
        ),
    ),
    (
        "coding",
        (
            "code", "coding", "python", "javascript", "typescript", "bug", "debug", "fix",
            "patch", "diff", "refactor", "function", "class", "module", "api", "fastapi",
            "test", "unittest", "pytest", "ast", "git", "repo", "build", "implement", "app",
            "website", "script", "error", "traceback", "compile", "lint",
            "कोड", "कोडिंग", "बग", "त्रुटि", "फ़िक्स", "फिक्स", "सुधार", "टेस्ट", "परीक्षण",
            "ऐप", "वेबसाइट", "एपीआई", "banao", "banado", "sudharo", "chalao",
        ),
    ),
    (
        "data",
        (
            "data", "csv", "tsv", "json", "jsonl", "sqlite", "sql", "query", "table", "schema",
            "profile", "statistics", "stats", "mean", "median", "histogram", "chart", "svg",
            "etl", "analytics", "dataset", "column", "null", "duplicate", "row", "metric",
            "डेटा", "विश्लेषण", "प्रोफ़ाइल", "प्रोफाइल", "चार्ट", "एसक्यूएल", "सीएसवी", "डेटाबेस",
        ),
    ),
    (
        "architecture",
        (
            "architecture", "architect", "adr", "design", "system design", "diagram", "mermaid",
            "contract", "interface", "blueprint", "microservice", "monolith", "scalability",
            "trade-off", "tradeoff", "component", "wireframe", "spec", "technical spec",
            "आर्किटेक्चर", "डिज़ाइन", "डिजाइन", "बदलाव",
        ),
    ),
    (
        "research",
        (
            "research", "search", "find", "investigate", "cite", "citation", "source", "brief",
            "compare", "comparison", "literature", "index", "document", "docs", "paper",
            "facts", "evidence", "knowledge", "lookup", "summarize", "summary", "read",
            "रिसर्च", "शोध", "खोज", "ढूंढ", "ढूँढ", "सारांश", "दस्तावेज़", "दस्तावेज", "jankari",
        ),
    ),
    (
        "writing",
        (
            "write", "draft", "email", "mail", "prd", "sop", "proposal", "changelog", "memo",
            "meeting", "blog", "post", "announcement", "tone", "rewrite", "copy", "executive",
            "newsletter", "presentation", "report", "letter", "message", "doc",
            "ईमेल", "मेल", "लिखो", "प्रस्ताव", "चेंजलॉग", "मीटिंग", "ब्रीफ", "रिपोर्ट", "likho",
        ),
    ),
    (
        "ops",
        (
            "goal", "task", "checklist", "milestone", "schedule", "remind", "reminder",
            "memory", "remember", "save", "store", "track", "digest", "status", "standup",
            "deadline", "calendar", "priority", "workflow", "organize", "ops", "productivity",
            "लक्ष्य", "कार्य", "शेड्यूल", "मेमोरी", "याद", "समय", "yaad",
        ),
    ),
    (
        "planning",
        (
            "plan", "roadmap", "strategy", "grill", "interview", "decompose", "breakdown",
            "team", "agent", "agents", "orchestrate", "coordinate", "multi-agent", "mission",
            "योजना", "प्लान", "रणनीति", "एजेंट", "एजेंट्स", "टीम", "kaam", "काम",
        ),
    ),
)


class IntakeBrief(BaseModel):
    """Normalized intake metadata retaining the verbatim original user text."""

    model_config = _FROZEN

    original_text: str
    normalized_text: str
    input_language: LanguageCode
    output_language: Literal["en"] = "en"
    devanagari_ratio: float = Field(ge=0.0, le=1.0)
    hinglish_hits: list[str] = Field(default_factory=list)
    detected_intents: list[str] = Field(default_factory=list)
    lexical_terms: list[str] = Field(default_factory=list)
    translation_mode: TranslationMode = "none"
    notes: list[str] = Field(default_factory=list)


class EnglishCheckResult(BaseModel):
    """Result of scanning assistant output for unquoted Devanagari script leaks."""

    model_config = _FROZEN

    compliant: bool
    devanagari_chars: int = Field(ge=0)
    sample_offenders: list[str] = Field(default_factory=list)
    allow_quoted: bool = True


def _normalize_digits(text: str) -> str:
    return text.translate(_DEVANAGARI_DIGITS)


def _extract_lexical_terms(text: str) -> list[str]:
    lower = text.lower()
    seen: set[str] = set()
    terms: list[str] = []
    for src, eng in _LEXICAL_GLOSSARY:
        if src in lower and eng not in seen:
            # Avoid matching short ASCII substrings inside unrelated English words.
            if src.isascii() and not re.search(rf"\b{re.escape(src)}\b", lower):
                continue
            seen.add(eng)
            terms.append(eng)
    return terms


def _detect_intents(normalized_lower: str, original_lower: str) -> list[str]:
    combined = f"{original_lower}\n{normalized_lower}"
    scores: list[tuple[int, str]] = []
    for intent, keywords in _INTENT_KEYWORDS:
        hits = 0
        for kw in keywords:
            if kw.isascii():
                if re.search(rf"\b{re.escape(kw)}\b", combined):
                    hits += 1
            elif kw in combined:
                hits += 1
        if hits > 0:
            scores.append((hits, intent))
    scores.sort(key=lambda item: (-item[0], item[1]))
    if not scores:
        return ["general"]
    return [intent for _cnt, intent in scores]


def normalize_intake(text: str) -> IntakeBrief:
    """Detect input language, normalize Devanagari digits, and extract English intents."""
    original = text if isinstance(text, str) else str(text)
    digit_normalized = _normalize_digits(original).strip()

    non_ws_chars = [ch for ch in digit_normalized if not ch.isspace()]
    total_non_ws = len(non_ws_chars)
    deva_count = len(_DEVANAGARI_LETTER_RE.findall(digit_normalized))
    deva_ratio = round(min(1.0, deva_count / total_non_ws), 4) if total_non_ws > 0 else 0.0

    latin_tokens = [tok.lower() for tok in _LATIN_WORD_RE.findall(digit_normalized)]
    hinglish_hits_ordered: list[str] = []
    seen_hits: set[str] = set()
    for tok in latin_tokens:
        if tok in _HINGLISH_MARKERS and tok not in seen_hits:
            seen_hits.add(tok)
            hinglish_hits_ordered.append(tok)
    hinglish_token_count = sum(1 for tok in latin_tokens if tok in _HINGLISH_MARKERS)
    hinglish_ratio = (hinglish_token_count / len(latin_tokens)) if latin_tokens else 0.0

    if deva_count > 0:
        if latin_tokens and deva_ratio < 0.45:
            input_language: LanguageCode = "mixed"
        else:
            input_language = "hi-deva"
    elif len(hinglish_hits_ordered) >= 2 or (
        len(hinglish_hits_ordered) == 1 and hinglish_ratio >= 0.25
    ):
        if hinglish_ratio < 0.2 and len(latin_tokens) >= 6:
            input_language = "mixed"
        else:
            input_language = "hi-roman"
    else:
        input_language = "en"

    lexical_terms = _extract_lexical_terms(digit_normalized)
    notes: list[str] = []
    if original != digit_normalized and any(ch in _DEVANAGARI_DIGITS for ch in original):
        notes.append("Normalized Devanagari numerals (0-9) for downstream analysis.")

    if input_language == "en":
        normalized_text = _MULTISPACE_RE.sub(" ", digit_normalized)
        translation_mode: TranslationMode = "none"
    else:
        translation_mode = "lexical-intent-extraction"
        notes.append(
            "Input detected as non-English/mixed; response will remain strictly in English."
        )
        notes.append(
            "Local lexical intent extraction used; connect a live LLM provider for idiomatic "
            "translation."
        )
        english_fragments = [
            tok for tok in _LATIN_WORD_RE.findall(digit_normalized) if tok.lower() not in seen_hits
        ]
        if lexical_terms:
            summary_parts = list(lexical_terms)
            for frag in english_fragments:
                low = frag.lower()
                if low not in {t.lower() for t in summary_parts} and len(frag) > 1:
                    summary_parts.append(frag)
            normalized_text = " ".join(summary_parts).strip()
        elif english_fragments:
            normalized_text = " ".join(english_fragments).strip()
        else:
            normalized_text = digit_normalized

        # Preserve any digits/numbers found in the normalized input.
        numbers = re.findall(r"\b\d+(?:\.\d+)?\b", digit_normalized)
        for num in numbers:
            if not re.search(rf"\b{re.escape(num)}\b", normalized_text):
                normalized_text = f"{normalized_text} {num}".strip()

    if not normalized_text:
        normalized_text = ""

    intents = _detect_intents(normalized_text.lower(), digit_normalized.lower())

    return IntakeBrief(
        original_text=original,
        normalized_text=normalized_text,
        input_language=input_language,
        output_language="en",
        devanagari_ratio=deva_ratio,
        hinglish_hits=hinglish_hits_ordered,
        detected_intents=intents,
        lexical_terms=lexical_terms,
        translation_mode=translation_mode,
        notes=notes,
    )


def _strip_allowed_quotes(text: str) -> str:
    cleaned = _FENCED_CODE_RE.sub("", text)
    cleaned = _BLOCKQUOTE_LINE_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub("", cleaned)
    cleaned = _DOUBLE_QUOTED_RE.sub("", cleaned)
    cleaned = _SINGLE_QUOTED_RE.sub("", cleaned)
    return cleaned


def check_english_compliance(text: str, allow_quoted: bool = True) -> EnglishCheckResult:
    """Verify that output text contains no unquoted Devanagari script leaks."""
    if not text:
        return EnglishCheckResult(
            compliant=True,
            devanagari_chars=0,
            sample_offenders=[],
            allow_quoted=allow_quoted,
        )
    target = _strip_allowed_quotes(text) if allow_quoted else text
    matches = _DEVANAGARI_CHAR_RE.findall(target)
    if not matches:
        return EnglishCheckResult(
            compliant=True,
            devanagari_chars=0,
            sample_offenders=[],
            allow_quoted=allow_quoted,
        )

    offenders: list[str] = []
    for run in re.findall(r"[\u0900-\u097F]+", target):
        if run not in offenders:
            offenders.append(run)
        if len(offenders) >= 5:
            break

    return EnglishCheckResult(
        compliant=False,
        devanagari_chars=len(matches),
        sample_offenders=offenders,
        allow_quoted=allow_quoted,
    )


def enforce_english_output(
    text: str,
    *,
    fallback_summary: str | None = None,
    allow_quoted: bool = True,
) -> tuple[str, EnglishCheckResult]:
    """Ensure final assistant text passes English-only compliance without silent fabrication."""
    check = check_english_compliance(text, allow_quoted=allow_quoted)
    if check.compliant:
        return text, check
    sanitized = re.sub(r"[\u0900-\u097F]+", "[non-English text omitted]", text)
    sanitized = _MULTISPACE_RE.sub(" ", sanitized).strip()
    if fallback_summary and len(sanitized.replace("[non-English text omitted]", "").strip()) < 10:
        sanitized = fallback_summary.strip()
    return sanitized, check_english_compliance(sanitized, allow_quoted=allow_quoted)


__all__ = [
    "EnglishCheckResult",
    "IntakeBrief",
    "IntentName",
    "check_english_compliance",
    "enforce_english_output",
    "normalize_intake",
]
