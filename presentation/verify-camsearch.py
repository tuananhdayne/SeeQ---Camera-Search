"""Verify exported document structure and editable PowerPoint content."""
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

output = Path(__file__).parent / "camsearch"
ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
with ZipFile(output / "CamSearch-pitch-deck.pptx") as archive:
    assert archive.testzip() is None
    slides = sorted(name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name))
    notes = [name for name in archive.namelist() if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", name)]
    assert len(slides) == len(notes) == 12
    total = 0
    for name in slides:
        text = ET.fromstring(archive.read(name)).findall(".//a:t", ns)
        assert len(text) >= 10, name
        total += len(text)
    print(f"PowerPoint: 12 slides, 12 notes, {total} editable text runs, ZIP integrity passed")
assert (output / "CamSearch-slides.pdf").read_bytes().startswith(b"%PDF-")
assert (output / "CamSearch-thumbnail.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
print("PDF and thumbnail file signatures passed")
