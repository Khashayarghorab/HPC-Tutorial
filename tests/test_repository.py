"""Offline checks for maintained course assets."""
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote
import zipfile

ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_notebooks_parse_compile_and_have_no_saved_outputs(self):
        notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 5)
        for path in notebooks:
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                for index, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] == "code":
                        self.assertEqual(cell["outputs"], [])
                        self.assertIsNone(cell["execution_count"])
                        compile("".join(cell["source"]), f"{path.name}:{index}", "exec")

    def test_relative_document_links(self):
        paths = [ROOT / "README.md", ROOT / "CHANGELOG.md", *ROOT.glob("docs/*.md"),
                 *ROOT.glob("notebooks/README.md"), *ROOT.glob("slides/README.md")]
        for path in paths:
            for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if target.startswith(("https://", "http://", "#", "mailto:")):
                    continue
                local = unquote(target.split("#", 1)[0])
                self.assertTrue((path.parent / local).exists(), f"{path}: {target}")

    def test_slide_archives(self):
        slides = sorted((ROOT / "slides").glob("*.pptx"))
        self.assertEqual(len(slides), 12)
        for path in slides:
            with zipfile.ZipFile(path) as archive:
                self.assertIsNone(archive.testzip(), path.name)
                self.assertIn("ppt/presentation.xml", archive.namelist())


if __name__ == "__main__":
    unittest.main()
