"""Helpers shared by the server and the trimming script: the API key, course codes, semesters and syllabus files."""

import getpass
import os
import re
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
KEY_NAME = "ANTHROPIC_API_KEY"
# The key lives once, outside every project build, so each new numbered build finds it.
HOME_KEY_FILE = Path.home() / ".alma" / ".env"


def _read_env_file(path: Path):
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name.strip() == KEY_NAME and value.strip():
                return value.strip().strip('"').strip("'")
    except OSError:
        pass
    return None


def load_api_key(ask_if_missing: bool = False) -> bool:
    """Find the API key and put it in the environment. Returns True if a key is available.

    Order: the environment (Render) > this project's .env > ~/.alma/.env. If none is found and
    ask_if_missing is set, asks for it once in VS Code's bottom panel (hidden while pasting)
    and saves it to ~/.alma/.env so no build ever asks again.
    """
    if os.environ.get(KEY_NAME):
        return True
    for path in (PROJECT_DIR / ".env", HOME_KEY_FILE):
        key = _read_env_file(path)
        if key:
            os.environ[KEY_NAME] = key
            return True
    if not ask_if_missing or not sys.stdin or not sys.stdin.isatty():
        return False

    print("\nAlma needs your Anthropic API key (one time only).")
    print("Paste it below and press Enter. It stays hidden while you paste.\n")
    key = getpass.getpass("API key: ").strip()
    if not key:
        print("No key entered.")
        return False
    HOME_KEY_FILE.parent.mkdir(mode=0o700, exist_ok=True)
    HOME_KEY_FILE.write_text(f"{KEY_NAME}={key}\n", encoding="utf-8")
    os.chmod(HOME_KEY_FILE, 0o600)
    os.environ[KEY_NAME] = key
    print(f"Saved. You won't be asked again (stored in {HOME_KEY_FILE}).\n")
    return True

# How a course code looks, in transcripts and syllabi. The default matches shapes like
# COR1-GB 1113, MKTG-GB.2365, MKT 101 and ECON101. Override with the CODE_REGEX environment variable.
DEFAULT_CODE_REGEX = r"(?<![A-Za-z])[A-Za-z]{2,5}\d?(?:-[A-Za-z]{2})?[ ._-]?\d{3,4}(?!\d)"
CODE_RE = re.compile(os.environ.get("CODE_REGEX", DEFAULT_CODE_REGEX))

# Semesters, in calendar order within a year.
SEASONS = {"winter": 0, "january": 0, "spring": 1, "summer": 2, "fall": 3, "autumn": 3}
SEASON_NAMES = {0: "Winter", 1: "Spring", 2: "Summer", 3: "Fall"}
# No word boundary before the season: watermarks can run into headings ("...COPYSummer 2026").
TERM_RE = re.compile(r"(Winter|January|Spring|Summer|Fall|Autumn)\s+(\d{4})\b", re.IGNORECASE)


def normalize(code: str) -> str:
    """One spelling per code: 'finc-gb.2302' and 'FINC GB 2302' both become 'FINCGB2302'."""
    return re.sub(r"[^A-Z0-9]", "", code.upper())


def display_code(code: str) -> str:
    """Readable spelling: 'cor1-gb_1155' and 'COR1-GB1155' both become 'COR1-GB 1155'."""
    code = re.sub(r"[._ ]+", " ", code.upper()).strip()
    return re.sub(r"(?<=[A-Z])(?=\d{3,4}$)", " ", code)


def parse_term(text: str):
    """'Spring 2026' -> (2026, 1). None if no semester is found."""
    match = TERM_RE.search(text or "")
    if not match:
        return None
    return int(match.group(2)), SEASONS[match.group(1).lower()]


def term_label(term) -> str:
    return f"{SEASON_NAMES[term[1]]} {term[0]}" if term else "Unknown"


def term_index(term) -> int:
    """Semesters as consecutive numbers, so distance in time is simple subtraction."""
    return term[0] * 4 + term[1]


def syllabus_filename(code: str, term, section: str = "") -> str:
    """'MKTG-GB 2365', (2026, 1), 'S1' -> 'MKTG-GB-2365_2026-Spring_S1.md' (no section: no last part)."""
    stem = display_code(code).replace(" ", "-")
    when = f"{term[0]}-{SEASON_NAMES[term[1]]}" if term else "unknown-term"
    section = re.sub(r"[^A-Za-z0-9]", "", section or "")
    return f"{stem}_{when}_{section}.md" if section else f"{stem}_{when}.md"


def section_from_name(name: str, code_match) -> str:
    """The section right after the course code in a crawler file name: 'ACCT-GB.2303.01_Fall-2026' -> '01'."""
    rest = Path(name).stem[code_match.end():] if code_match else ""
    return re.sub(r"[^A-Za-z0-9]", "", rest.split("_")[0])


HEADER_FIELDS = ("Code", "Title", "Semester", "Professor")


def parse_syllabus(text: str) -> dict:
    """Split a trimmed syllabus file into its header fields and its body (after the '---' line)."""
    header, _, body = text.partition("\n---")
    fields = {}
    for line in header.splitlines():
        name, sep, value = line.partition(":")
        if sep and name.strip() in HEADER_FIELDS:
            fields[name.strip()] = value.strip()
    return {"fields": fields, "body": body.lstrip("-\n").strip()}


def known(value: str) -> bool:
    return bool(value) and value.strip().lower() not in {"unknown", "n/a", "none", "tbd", "tba"}


def read_syllabus(text: str, name: str = ""):
    """Header and body of one trimmed syllabus, or None if it has no usable course code.
    name is the file's name, used for the code if the header lacks one."""
    parsed = parse_syllabus(text)
    fields = parsed["fields"]
    match = CODE_RE.search(fields.get("Code", "")) or CODE_RE.search(Path(name).stem)
    if not match:
        return None
    return {
        "key": normalize(match.group(0)),
        "code": display_code(match.group(0)),
        "title": fields.get("Title", ""),
        "term": parse_term(fields.get("Semester", "")),
        "professor": fields.get("Professor", "") if known(fields.get("Professor", "")) else "",
        "body": parsed["body"],
        "name": name,
        "id": name,
        "section": (Path(name).stem.split("_") + ["", "", ""])[2],
    }


def read_syllabus_file(path: Path):
    return read_syllabus(path.read_text(encoding="utf-8"), path.name)
