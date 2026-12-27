"""Check tracked, staged and non-ignored candidate files without logging matched text."""
import hashlib
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
# Only these reviewed README screenshots may contain binary data.
SCREENSHOT_SHA256 = {
    "docs/images/local-citations.png": "ae6f28d69bffbfe5d2e1a1e7b3fb11894015e434e319cbfa4789dfe58d5dcd18",
    "docs/images/replay-abstention.png": "1f3d27ebe7b9930d34bddcef5e2157a20953cc3b7421eedb6f9cea1f2dca654f",
}
SAFE_DATA = {"knowledge_corpus.jsonl", "generation_questions.jsonl", "p5_local.jsonl",
             "p6_corpus.jsonl", "p6_questions.jsonl", "p6_challenge.jsonl"}
DENIED = {"raw", "review", "results", "models", "weights", ".venv", "__pycache__", "node_modules"}
PATTERNS = {
    "private key": rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----",
    "API token": rb"(?<![\w-])(?:sk-[\w-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[\w]{25,})",
    "database URL": rb"(?:postgres(?:ql)?|mysql)://[^/\s:]+:[^/\s@]+@",
    "credential assignment": rb"""(?im)^[ \t]*(?:export[ \t]+)?(?:\w*_)?(?:password|api_key|secret_key|access_token)[ \t]*=[ \t]*['"]?(?!os\.|None\b|env\(|\$\{)[a-z0-9_!+/@=-]{8,}""",
    "possible identity number": rb"(?<![A-Za-z0-9])(?:[1-9]\d{5}(?:19|20)\d{9}[\dXx])(?![A-Za-z0-9])",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


@lru_cache
def local_secrets():
    values = dotenv_values(ROOT / ".env", interpolate=False)
    return [values[key].encode() for key in ("DEEPSEEK_API_KEY", "POSTGRES_PASSWORD")
            if values.get(key) and len(values[key]) >= 8]


def check(name, data):
    path = Path(name)
    if ((path.name.startswith(".env") and path.name != ".env.example")
            or DENIED.intersection(path.parts) or path.name.endswith("Zone.Identifier")
            or path.suffix.lower() in {".pem", ".key", ".db", ".sqlite", ".bak", ".bin", ".pt", ".safetensors"}
            or (path.suffix.lower() == ".sql" and name != "deploy/init.sql")
            or (name.startswith("evals/datasets/") and path.name not in SAFE_DATA)):
        yield "unexpected path"
    if name in SCREENSHOT_SHA256:
        if hashlib.sha256(data).hexdigest() != SCREENSHOT_SHA256[name]:
            yield "unreviewed screenshot"
    elif b"\x00" in data or len(data) > 5_000_000:
        yield "binary or oversized file"
    if any(secret in data for secret in local_secrets()):
        yield "local credential value"
    for label, pattern in PATTERNS.items():
        if re.search(pattern, data):
            yield label
    if name.endswith((".jsonl", ".json", ".csv")):
        if re.search(rb"(?<![\d.])1[3-9]\d{9}(?![\d.])", data):
            yield "possible phone number"
        if re.search(rb'(?i)"(?:patient_name|patient_id|id_card|phone_number|medical_record_id)"\s*:', data):
            yield "possible patient data"


def main():
    files = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode().split("\0")
    issues = set()
    for name in filter(None, files):
        path = ROOT / name
        if path.is_symlink():
            issues.add((name, "symlink"))
        elif path.is_file():
            issues.update((name, label) for label in check(name, path.read_bytes()))
    for name in git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode().split("\0"):
        if name:
            issues.update((name, label) for label in check(name, git("show", ":" + name)))
    for name, label in sorted(issues):
        print(name, label)
    print(f"{len(files)-1} candidate paths, {len(issues)} findings")
    return bool(issues)


if __name__ == "__main__":
    sys.exit(main())
