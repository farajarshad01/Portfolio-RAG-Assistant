"""What gets indexed, and what gets scrubbed first.

The rules are plain data so they can be read, reviewed and unit-tested.
Nothing here calls an API: it runs offline, on your machine or in CI.
"""
import re
from pathlib import PurePosixPath

# --------------------------------------------------------------------------
# 1. Which files go into the index
# --------------------------------------------------------------------------
INCLUDE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".mjs", ".ts", ".tsx",      # code
    ".md",                                             # docs
    ".yml", ".yaml", ".toml", ".txt", ".json",         # config
}
JSON_ALLOWLIST = {"package.json"}   # other .json files tend to be data dumps
EXCLUDE_DIRS = {
    ".git", "node_modules", "dist", "build", ".next", "__pycache__",
    ".venv", "venv", ".idea", ".vscode", ".devcontainer",
}
EXCLUDE_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml",   # no retrieval value
    "AGENTS.md", "CLAUDE.md",                             # instructions for AI tools:
}                                                          # a prompt-injection risk if retrieved
MAX_FILE_BYTES = 200_000


def should_index(rel_path: str, size_bytes: int) -> tuple[bool, str]:
    """Return (include?, reason). `rel_path` uses forward slashes."""
    p = PurePosixPath(rel_path)
    if any(part in EXCLUDE_DIRS for part in p.parts[:-1]):
        return False, "excluded directory"
    name = p.name
    if name in EXCLUDE_FILES:
        return False, "excluded file (lockfile or AI-tool instructions)"
    if name == ".env.example":
        return (size_bytes <= MAX_FILE_BYTES), "ok"
    if name.startswith(".env"):
        return False, "environment file"
    ext = p.suffix.lower()
    if ext not in INCLUDE_EXTENSIONS:
        return False, "unsupported type (css, images, notebooks, ...)"
    if ext == ".json" and name not in JSON_ALLOWLIST:
        return False, "json data file"
    if size_bytes > MAX_FILE_BYTES:
        return False, "too large"
    return True, "ok"


# --------------------------------------------------------------------------
# 2. What gets masked inside the files we do index.
#    Replacements stay on the same line, so line numbers never shift.
#    Contact details are NOT masked: the owner chose to share them.
# --------------------------------------------------------------------------
_SECRET_WORDS = r"(?:password|passwd|pwd|secret|token|api[_-]?key)"

# (name, pattern, replacement): specific token shapes first, generic rules last.
REDACTIONS = [
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), "[REDACTED_JWT]"),
    ("shopify_token", re.compile(r"shpat_[A-Za-z0-9]{6,}"), "[REDACTED_SHOPIFY_TOKEN]"),
    ("google_key", re.compile(r"AIza[0-9A-Za-z_-]{20,}"), "[REDACTED_GOOGLE_KEY]"),
    ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}"), "[REDACTED_API_KEY]"),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    ("bcrypt_hash", re.compile(r"\$2[aby]\$\d{2}\$[./A-Za-z0-9]{53}"), "[REDACTED_HASH]"),
    # JS: process.env.SOMETHING_SECRET || 'fallback'
    ("js_env_fallback",
     re.compile(r"""(process\.env\.\w*(?:SECRET|KEY|TOKEN|PASSWORD)\w*\s*\|\|\s*)(['"])[^'"\n]+\2"""),
     r"\1\2[REDACTED]\2"),
    # Python: os.getenv("SOMETHING_SECRET", "fallback")
    ("py_env_default",
     re.compile(r"""((?:getenv|environ\.get)\(\s*['"]\w*(?:SECRET|KEY|TOKEN|PASSWORD)\w*['"]\s*,\s*)(['"])[^'"\n]+\2"""),
     r"\1\2[REDACTED]\2"),
    # bcrypt.hashSync('plain-text-password', 10)
    ("hash_literal", re.compile(r"""((?:hashSync|hash)\(\s*)(['"])[^'"\n]+\2"""), r"\1\2[REDACTED]\2"),
    # // Create Admin User (password: something): only inside a comment, so type
    # hints such as `def f(password: str)` are left alone
    ("password_comment",
     re.compile(r"(?i)((?://|#|/\*|<!--)[^\n]*?\(password:\s*)[^)\n]+(\))"), r"\1[REDACTED]\2"),
]

# password = "something", secret: 'something'. Only masked when the value looks like a
# secret (8+ chars with a digit or capital letter, or 20+ chars), so storage-key names
# such as TOKEN_KEY = 'trace_token' are left alone.
SECRET_ASSIGNMENT = re.compile(
    r"""(?i)\b(\w*""" + _SECRET_WORDS + r"""\w*\s*[:=]\s*)(['"])([^'"\n]{6,})\2""")


def _looks_secret(value: str) -> bool:
    return len(value) >= 20 or (len(value) >= 8 and (any(c.isdigit() for c in value) or any(c.isupper() for c in value)))


def _mask_assignments(text: str) -> tuple[str, int]:
    count = 0

    def repl(m: "re.Match") -> str:
        nonlocal count
        if _looks_secret(m.group(3)):
            count += 1
            return f"{m.group(1)}{m.group(2)}[REDACTED]{m.group(2)}"
        return m.group(0)

    return SECRET_ASSIGNMENT.sub(repl, text), count


# Markdown tables such as "| Admin | admin@example.com | the-password |":
# mask the cell that follows an email cell. Applied to .md files only.
MARKDOWN_REDACTIONS = [
    ("md_credential_table",
     re.compile(r"(\|\s*[\w.+-]+@[\w-]+(?:\.[\w-]+)+\s*\|\s*)[^|\n]+?(\s*\|)"),
     r"\1[REDACTED]\2"),
]

# Token shapes that must never survive redaction (final safety check).
LEFTOVER_CHECKS = {name: pat for name, pat, _ in REDACTIONS[:6]}


def redact(text: str, is_markdown: bool = False) -> tuple[str, dict[str, int]]:
    """Mask secrets. Returns (clean_text, {rule_name: number_of_hits})."""
    hits: dict[str, int] = {}
    rules = REDACTIONS + (MARKDOWN_REDACTIONS if is_markdown else [])
    for name, pattern, replacement in rules:
        text, count = pattern.subn(replacement, text)
        if count:
            hits[name] = hits.get(name, 0) + count
    text, n = _mask_assignments(text)
    if n:
        hits["secret_assignment"] = n
    return text, hits


def find_leftovers(text: str) -> list[str]:
    """Names of token shapes still present in `text` (should always be empty)."""
    return [name for name, pat in LEFTOVER_CHECKS.items() if pat.search(text)]
