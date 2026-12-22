"""Offline checks for maintained course assets."""
import json
from pathlib import Path
import re
import struct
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
                 *ROOT.glob("notebooks/README.md"), *ROOT.glob("slides/README.md"),
                 ROOT / "assets/README.md"]
        for path in paths:
            for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if target.startswith(("https://", "http://", "#", "mailto:")):
                    continue
                local = unquote(target.split("#", 1)[0])
                self.assertTrue((path.parent / local).exists(), f"{path}: {target}")

    def test_illustrations_are_valid_and_embedded(self):
        assets = set((ROOT / "assets").rglob("*.png"))
        self.assertEqual(len(assets), 32)
        referenced = set()
        for doc in [ROOT / "README.md", *ROOT.glob("docs/*.md")]:
            for target in re.findall(r"!\[[^\]]+\]\(([^)]+\.png)\)", doc.read_text(encoding="utf-8")):
                referenced.add((doc.parent / unquote(target)).resolve())
        self.assertEqual(referenced, {p.resolve() for p in assets})
        for asset in assets:
            header = asset.read_bytes()[:24]
            self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n", asset.name)
            self.assertEqual(header[12:16], b"IHDR", asset.name)
            width, height = struct.unpack(">II", header[16:24])
            self.assertEqual((width, height), (1500, 410 if asset.name == "banner.png" else 780))

    def test_slide_archives(self):
        slides = sorted((ROOT / "slides").glob("*.pptx"))
        self.assertEqual(len(slides), 12)
        for path in slides:
            with zipfile.ZipFile(path) as archive:
                self.assertIsNone(archive.testzip(), path.name)
                self.assertIn("ppt/presentation.xml", archive.namelist())


if __name__ == "__main__":
    unittest.main()
