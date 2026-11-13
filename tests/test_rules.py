import unittest

from ingest.rules import find_leftovers, redact, should_index


class ShouldIndexTests(unittest.TestCase):
    def test_includes_code_docs_and_env_example(self):
        for path in ["app/main.py", "src/App.jsx", "README.md", "package.json", ".env.example", ".github/workflows/x.yml"]:
            self.assertTrue(should_index(path, 1000)[0], path)

    def test_excludes_agent_files_lockfiles_and_env(self):
        for path in ["AGENTS.md", "CLAUDE.md", "package-lock.json", "yarn.lock", ".env", ".env.local"]:
            self.assertFalse(should_index(path, 1000)[0], path)

    def test_excludes_directories_assets_data_and_big_files(self):
        self.assertFalse(should_index("node_modules/x/index.js", 10)[0])
        self.assertFalse(should_index(".devcontainer/devcontainer.json", 10)[0])
        self.assertFalse(should_index("src/styles.css", 10)[0])
        self.assertFalse(should_index("public/logo.png", 10)[0])
        self.assertFalse(should_index("data/big.json", 10)[0])
        self.assertFalse(should_index("src/huge.js", 500_000)[0])


class RedactTests(unittest.TestCase):
    def test_masks_token_shapes(self):
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoiYW5vbiJ9.abcdefghijklmnop"
        text = f"const k = '{jwt}'; token = 'shpat_abcdef123456'; key = 'AIza{'x' * 30}'"
        out, hits = redact(text)
        self.assertNotIn("eyJhbGci", out)
        self.assertNotIn("shpat_abcdef", out)
        self.assertNotIn("AIza", out)
        self.assertEqual(find_leftovers(out), [])
        self.assertIn("jwt", hits)

    def test_masks_env_fallbacks_in_js_and_python(self):
        js, _ = redact("const S = process.env.SESSION_SECRET || 'super-known-default';")
        self.assertNotIn("super-known-default", js)
        self.assertIn("process.env.SESSION_SECRET", js)
        py, _ = redact('KEY = os.getenv("API_TOKEN", "fallback-value")')
        self.assertNotIn("fallback-value", py)

    def test_masks_hash_literals_and_password_comments(self):
        out, _ = redact("bcrypt.hashSync('plain-secret', 10) // admin (password: plain-secret)")
        self.assertNotIn("plain-secret", out)

    def test_masks_secret_assignments_but_not_normal_code(self):
        out, _ = redact('password = "hunter2hunter2"')
        self.assertNotIn("hunter2", out)
        normal = ('password_hash TEXT NOT NULL, <li key="project-1">{token}</li>\n'
                  "def _hash_password(password: str) -> str:\n"
                  "const TOKEN_KEY = 'trace_token';")
        self.assertEqual(redact(normal)[0], normal)

    def test_markdown_credential_table(self):
        row = "| Admin | admin@example.com | s3cretpass |"
        out, _ = redact(row, is_markdown=True)
        self.assertNotIn("s3cretpass", out)
        self.assertIn("admin@example.com", out)
        self.assertEqual(redact(row, is_markdown=False)[0], row)  # only for .md files

    def test_keeps_line_count_and_contact_details(self):
        text = "line1\nemail: me@example.com\nphone: +92 300 0000000\nline4"
        out, _ = redact(text)
        self.assertEqual(out, text)
        t2 = "a\nconst k = 'eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoiYW5vbiJ9.abcdefghijklmnop'\nb"
        self.assertEqual(redact(t2)[0].count("\n"), t2.count("\n"))


if __name__ == "__main__":
    unittest.main()
