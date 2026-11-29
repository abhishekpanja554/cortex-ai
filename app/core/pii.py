import re

_PHONE_LEFT = r"(?<![\w$/+-])(?<!\d[.,])"
_PHONE_RIGHT = r"(?![\w/-])(?![.,]\d)"

_PATTERNS = {
    "EMAIL": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "PHONE": re.compile(
        _PHONE_LEFT + r"(?:"
        r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"  
        r"|(?:\+91[-\s]?)?[6-9]\d{4}[-\s]\d{5}"                       
        r"|\d{3}[-\s]\d{4}"                                           
        r")" + _PHONE_RIGHT
    ),
}

PII_LABELS = tuple(_PATTERNS)
PLACEHOLDER = re.compile(r"\[[A-Z_]+_\d+\]")
# Text that already reads like a placeholder the vault could issue ("[PHONE_1]" in a template note).
_PLACEHOLDER_LOOKALIKE = re.compile(r"\[(" + "|".join(PII_LABELS) + r")_\d+\]")
MAX_PLACEHOLDER_CHARS = 20


class PiiVault:
    """Swaps PII for numbered placeholders before text goes to the LLM, and back afterwards. One per request.

    The same value always gets the same placeholder, so the model can tell that two sources
    (or a source and the question) mention the same email.
    """

    def __init__(self) -> None:
        self.placeholders: dict[str, str] = {}  # "[EMAIL_1]" -> "dan@example.com"
        self._placeholder_by_value: dict[tuple[str, str], str] = {}
        self._next_number: dict[str, int] = {}
        self.count = 0

    def mask(self, text: str) -> str:
        """Expects raw text: masking already-masked text would hide the placeholders themselves."""
        # A literal "[PHONE_1]" is hidden like a value, so unmask() gives back the literal text and
        # never the real phone the vault may also have numbered [PHONE_1]. Not counted as PII.
        text = _PLACEHOLDER_LOOKALIKE.sub(lambda m: self._placeholder_for(m.group(1), m.group(0)), text)
        for label, pattern in _PATTERNS.items():
            text, n = pattern.subn(lambda m, label=label: self._placeholder_for(label, m.group(0)), text)
            self.count += n
        return text

    def unmask(self, text: str) -> str:
        return PLACEHOLDER.sub(lambda m: self.placeholders.get(m.group(0), m.group(0)), text)

    def mask_data(self, data):
        """mask() every string inside nested dicts and lists (e.g. a tool result)."""
        return _map_strings(data, self.mask)

    def unmask_data(self, data):
        """unmask() every string inside nested dicts and lists (e.g. tool arguments the model wrote)."""
        return _map_strings(data, self.unmask)

    def _placeholder_for(self, label: str, value: str) -> str:
        key = (label, value)
        if key not in self._placeholder_by_value:
            number = self._next_number.get(label, 0) + 1
            self._next_number[label] = number
            placeholder = f"[{label}_{number}]"
            self._placeholder_by_value[key] = placeholder
            self.placeholders[placeholder] = value
        return self._placeholder_by_value[key]


class StreamUnmasker:
    """Unmasks a streamed answer whose placeholders may be split across pieces ("[PHO" + "NE_1]")."""

    def __init__(self, vault: PiiVault) -> None:
        self.vault = vault
        self._held = ""

    def feed(self, piece: str) -> str:
        """Returns the text that's safe to send now; holds back a trailing "[..." that may be a placeholder."""
        text = self._held + piece
        start = text.rfind("[")
        if start != -1 and "]" not in text[start:] and len(text) - start <= MAX_PLACEHOLDER_CHARS:
            self._held = text[start:]
            text = text[:start]
        else:
            self._held = ""
        return self.vault.unmask(text)

    def flush(self) -> str:
        text, self._held = self._held, ""
        return self.vault.unmask(text)


def _map_strings(value, fn):
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, dict):
        return {k: _map_strings(v, fn) for k, v in value.items()}
    if isinstance(value, list):
        return [_map_strings(v, fn) for v in value]
    return value
