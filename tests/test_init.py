import tempfile
import unittest
from pathlib import Path

from llm_index.cli import (
    CODEX_BLOCK_BEGIN,
    CODEX_BLOCK_END,
    LLMDEX_MD_CONTENT,
    _ensure_codex_agents_md,
)


class CodexAgentsMdTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "AGENTS.md"

    def tearDown(self):
        self.folder.cleanup()

    def test_creates_agents_md(self):
        _ensure_codex_agents_md(self.path)
        text = self.path.read_text()
        self.assertTrue(text.startswith(CODEX_BLOCK_BEGIN))
        self.assertIn(LLMDEX_MD_CONTENT.rstrip(), text)

    def test_appends_and_is_idempotent(self):
        self.path.write_text("# Mine\n")
        _ensure_codex_agents_md(self.path)
        first = self.path.read_text()
        _ensure_codex_agents_md(self.path)
        self.assertEqual(self.path.read_text(), first)
        self.assertTrue(first.startswith("# Mine\n\n" + CODEX_BLOCK_BEGIN))
        self.assertEqual(first.count(CODEX_BLOCK_BEGIN), 1)

    def test_replaces_stale_block_and_keeps_surroundings(self):
        self.path.write_text(f"before\n\n{CODEX_BLOCK_BEGIN}\nSTALE-CONTENT\n{CODEX_BLOCK_END}\n\nafter\n")
        _ensure_codex_agents_md(self.path)
        text = self.path.read_text()
        self.assertNotIn("STALE-CONTENT", text)
        self.assertTrue(text.startswith("before\n\n" + CODEX_BLOCK_BEGIN))
        self.assertTrue(text.endswith(CODEX_BLOCK_END + "\n\nafter\n"))


if __name__ == "__main__":
    unittest.main()
