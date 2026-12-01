import json
import unittest
from pathlib import Path


class VercelConfigTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path("vercel.json").read_text(encoding="utf-8"))

    def test_every_api_path_goes_to_the_one_python_function(self):
        rewrites = {r["source"]: r["destination"] for r in self.cfg["rewrites"]}
        self.assertEqual(rewrites.get("/api/(.*)"), "/api/index")

    def test_the_frontend_is_built_into_the_folder_vercel_serves(self):
        self.assertIn("npm run build", self.cfg["buildCommand"])
        self.assertEqual(self.cfg["outputDirectory"], "web/dist")

    def test_the_function_bundles_the_app_and_the_index_and_leaves_out_the_rest(self):
        fn = self.cfg["functions"]["api/index.py"]
        self.assertIn("index/**", fn["includeFiles"])
        self.assertIn("app/**", fn["includeFiles"])
        for folder in ("tests", "web", "repos", "data"):
            self.assertIn(f"{folder}/**", fn["excludeFiles"])

    def test_the_entry_file_exposes_the_fastapi_app(self):
        text = Path("api/index.py").read_text(encoding="utf-8")
        self.assertIn("from app.api import app", text)


if __name__ == "__main__":
    unittest.main()
