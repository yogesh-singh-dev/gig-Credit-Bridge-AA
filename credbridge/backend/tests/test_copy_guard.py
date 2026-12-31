"""Copy guard: banned overclaim phrases must not appear in user-facing copy."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]  # repo-fixed/
BANNED = ["loan guaranteed", "guaranteed loan", "pre-approved",
          "production-grade", "official credit score"]
# Brain.md quotes the banned term in a 'never use' rule; exclude it.
SCAN = [ROOT / "README.md", ROOT / "credbridge" / "docs",
        ROOT / "credbridge" / "frontend" / "src"]

def test_no_banned_copy():
    hits = []
    for base in SCAN:
        files = [base] if base.is_file() else list(base.rglob("*"))
        for f in files:
            if f.is_file() and f.suffix in {".md", ".tsx", ".ts"}:
                text = f.read_text(encoding="utf-8", errors="ignore").lower()
                for phrase in BANNED:
                    if phrase in text:
                        hits.append(f"{f.relative_to(ROOT)}: {phrase}")
    assert not hits, f"Banned copy found: {hits}"
