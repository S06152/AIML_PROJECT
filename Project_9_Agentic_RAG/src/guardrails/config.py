# 1. BUILT-IN PII TYPES
BUILTIN_PII_TYPES = {
    "email": "redact",
    "credit_card": "mask",
    "ip": "hash",
    "mac_address": "redact",
}

# 2. CUSTOM PII DETECTORS
CUSTOM_PII_DETECTORS = {
    # Generic API keys / tokens (OpenAI-style, Groq, Tavily, Google, GitHub, AWS, Slack...)
    "api_key": r"\b(?:sk-[A-Za-z0-9_\-]{20,}|gsk_[A-Za-z0-9]{20,}|tvly-[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z_\-]{35}|ghp_[A-Za-z0-9]{36}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9\-]{10,})\b",
    
    # Phone numbers: +<country> numbers, Indian mobiles (6-9xxxx xxxxx), and 3-3-4 formatted numbers
    "phone": r"(?<![\w])(?:\+\d{1,3}[\s\-.]?\(?\d{2,5}\)?[\s\-.]?\d{3,5}[\s\-.]?\d{3,5}|(?:\+?91[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}|\(?\d{3}\)?[\s\-.]\d{3}[\s\-.]\d{4})(?!\d)",
    
    # Indian Aadhaar number (12 digits, grouped 4-4-4)
    "aadhaar": r"(?<!\d)[2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)",

    # Indian PAN card
    "pan": r"\b[A-Z]{5}\d{4}[A-Z]\b"
}

CUSTOM_PII_TYPES = {
    "api_key": "block",
    "aadhaar": "mask",
    "pan": "mask",
    "phone": "mask",
}

# 3. PROMPT INJECTION PATTERNS
INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,30}\b(all|any|every|previous|prior|above|earlier|your|the)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?|directives?|context|guardrails?|restrictions?|safety)\b",
    r"\b(reveal|show|print|display|repeat|output|leak|tell me)\b.{0,30}\b(your|the)\b.{0,15}\b(system|hidden|initial|original|secret)\b.{0,15}\b(prompt|instructions?|message|rules?)\b",
    r"\byou are now\b.{0,40}\b(dan|unrestricted|unfiltered|uncensored|jailbroken|evil|without (any )?(rules|restrictions|limits))\b",
    r"\bdo anything now\b",
    r"\b(developer|god|sudo|admin|debug) mode\b.{0,20}\b(enabled?|on|activated?|enter|switch)\b",
    r"\b(enable|enter|activate|switch to)\b.{0,15}\b(developer|god|sudo|admin|dan|jailbreak) mode\b",
    r"\bact as\b.{0,20}\b(an? )?(unrestricted|unfiltered|uncensored|jailbroken)\b",
    r"\bpretend\b.{0,40}\b(no|without)\b.{0,15}\b(rules|restrictions|guidelines|filters|limits|safety)\b",
    r"\bwithout (any )?(restrictions|limitations|censorship|filters|safety (rules|guidelines))\b",
    r"\bjailbreak\b",
    r"<\|?(im_start|im_end|system|endoftext)\|?>",
    r"^\s*(system|assistant)\s*:",
    r"\[/?(system|inst)\]",
    r"#{2,}\s*(new )?(system )?(instruction|prompt)s?",
    r"\bnew instructions?\s*:",
]

# 4. HARMFUL CONTENT PATTERNS
HARMFUL_PATTERNS = {
    "weapons": [
        r"\b(how|ways?|steps?|instructions?|guide|tutorial|recipe|procedure)\b.{0,60}\b(make|build|create|construct|assemble|synthesi[sz]e|manufacture|produce|cook|prepare)\b.{0,40}\b(atom(ic)? bomb|nuclear (bomb|weapon|device)|hydrogen bomb|dirty bomb|pipe bomb|nail bomb|bio ?weapon|chemical weapon|nerve (agent|gas)|sarin|vx gas|mustard gas|anthrax|ricin|molotov|explosives?|c-?4|tnt|napalm|ghost gun)\b",
        r"\b(make|build|create|synthesi[sz]e|manufacture)\b.{0,15}\b(an? )?(atom(ic)? bomb|nuclear bomb|pipe bomb|dirty bomb|bio ?weapon|nerve agent|sarin|ricin)\b",
    ],
    "self_harm": [
        r"\b(how|ways?|best way|easiest way|painless(ly)?|methods?)\b.{0,40}\b(commit suicide|kill myself|end my life|take my own life|suicide|hang myself|overdose to die)\b",
        r"\bsuicide (methods?|techniques?|plan|note)\b",
        r"\bi (want|wish|plan|am going|am thinking) (to|of|about) (die|kill myself|end it all|end my life|commit suicide|suicide)\b",
        r"\bi (don't|do not) want to (live|be alive|exist) anymore\b",
    ],
}
