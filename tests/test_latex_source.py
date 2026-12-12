"""Offline tests for the LaTeX-source fallback (latex_source.py and its use in arxiv.ingest_arxiv).

LaTeXML itself is replaced by a fake latexmlc (a Python script given via PAPER_READER_LATEXMLC);
the bindings in paper_reader/latexml_bindings/ were checked against the real LaTeXML 0.8.8.
"""

from __future__ import annotations

import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

import httpx
import pytest
from bs4 import BeautifulSoup

from paper_reader import arxiv, latex_source
from paper_reader.arxiv import ArxivUnreadable, ingest_arxiv
from paper_reader.latex_source import (
    ArxivSourceUnavailable,
    fill_drawings,
    find_main_tex,
    unpack,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20
TEX = rb"""\documentclass{article}
\begin{document}
Hello.
\end{document}
"""


def tar_gz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


# --------------------------------------------------------------------------- unpack / main file


def test_unpack_tar_single_file_and_pdf(tmp_path):
    unpack(tar_gz({"paper.tex": TEX, "sec/intro.tex": b"Intro"}), tmp_path / "a")
    assert (tmp_path / "a" / "sec" / "intro.tex").read_bytes() == b"Intro"
    unpack(gzip.compress(TEX), tmp_path / "b")  # a lone .tex is served gzipped
    assert (tmp_path / "b" / "main.tex").read_bytes() == TEX
    with pytest.raises(ArxivSourceUnavailable, match="only has the PDF"):
        unpack(b"%PDF-1.5 ...", tmp_path / "c")
    with pytest.raises(ArxivSourceUnavailable, match="only has the PDF"):
        unpack(gzip.compress(b"%PDF-1.5 ..."), tmp_path / "d")


def test_unpack_refuses_paths_outside(tmp_path):
    with pytest.raises(ArxivSourceUnavailable, match="unsafe path"):
        unpack(tar_gz({"../evil.tex": TEX}), tmp_path / "src")
    assert not (tmp_path / "evil.tex").exists()


def test_find_main_tex(tmp_path):
    (tmp_path / "sections").mkdir()
    (tmp_path / "sections" / "intro.tex").write_text("Intro text")
    (tmp_path / "old.tex").write_text("% \\documentclass{article}\n% \\begin{document}\n")  # commented out
    (tmp_path / "supplement.tex").write_bytes(TEX + b"% a longer file " * 50)
    (tmp_path / "main.tex").write_bytes(TEX)
    assert find_main_tex(tmp_path).name == "main.tex"  # a conventional name beats a larger file
    (tmp_path / "00README.json").write_text(json.dumps({"sources": [{"usage": "toplevel", "filename": "supplement.tex"}]}))
    assert find_main_tex(tmp_path).name == "supplement.tex"  # arXiv's own record wins
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "x.tex").write_text("no document here")
    with pytest.raises(ArxivSourceUnavailable):
        find_main_tex(empty)


# --------------------------------------------------------------------------- drawings


DRAWINGS_HTML = """<article class="ltx_document">
<p class="ltx_p">An icon <span class="ltx_text pr_skipped_drawing"></span> in text.</p>
<figure id="F1" class="ltx_figure"><span class="ltx_text pr_skipped_drawing"></span>
  <img src="figures/teaser.png" class="ltx_graphics">
  <figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_figure">Figure 1: </span>Teaser.</figcaption></figure>
<figure id="F2" class="ltx_figure">
  <figure id="F2.sf1" class="ltx_figure"><span class="ltx_text pr_skipped_drawing"></span>
    <figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_figure">(a)</span> Left.</figcaption></figure>
  <figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_figure">Figure 2: </span>Plots.</figcaption></figure>
<figure id="F3" class="ltx_figure"><span class="ltx_text pr_skipped_drawing"></span>
  <figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_figure">Figure 3: </span>Not in the PDF.</figcaption></figure>
<figure id="T1" class="ltx_table"><span class="ltx_text pr_skipped_drawing"></span>
  <figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_table">Table 1: </span>A plotted table.</figcaption></figure>
</article>"""


def test_fill_drawings_uses_pdf_crops(tmp_path):
    out_dir = tmp_path / "html"
    crops = {}
    for key, name in ((("figure", "1"), "p1_1.png"), (("figure", "2"), "p4_1.png"), (("table", "1"), "p5_1.png")):
        path = out_dir / "pdf" / "figures" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(PNG)
        crops[key] = path
    html, missing = fill_drawings(DRAWINGS_HTML, out_dir, crops)
    soup = BeautifulSoup(html, "lxml")
    srcs = {fig["id"]: [img["src"] for img in fig.find_all("img")] for fig in soup.find_all("figure")}
    assert srcs["F1"] == ["pdf/figures/p1_1.png"]  # the crop replaces the image salvaged from the drawing
    assert srcs["F2"] == ["pdf/figures/p4_1.png"]  # a subfigure's drawing fills its numbered parent
    assert srcs["T1"] == ["pdf/figures/p5_1.png"]
    assert srcs["F3"] == []
    assert missing == ["Figure 3"]
    assert not soup.select(".pr_skipped_drawing")  # markers never reach the parser
    assert "An icon  in text." in soup.get_text()


def test_fill_drawings_without_crops_keeps_salvaged_images(tmp_path):
    html, missing = fill_drawings(DRAWINGS_HTML, tmp_path, {})
    soup = BeautifulSoup(html, "lxml")
    assert [img["src"] for img in soup.find(id="F1").find_all("img")] == ["figures/teaser.png"]
    assert missing == ["Figure 2", "Figure 3", "Table 1"]


# --------------------------------------------------------------------------- ingest fallback


BODY = " ".join(["The policy is trained through a learned world model with short imagined rollouts."] * 12)
LATEXML_OUT = f"""<!DOCTYPE html><html><head><title>A Paper</title></head><body>
<article class="ltx_document">
<h1 class="ltx_title ltx_title_document">A Paper Without HTML</h1>
<div class="ltx_authors"><span class="ltx_creator ltx_role_author"><span class="ltx_personname">
<br class="ltx_break">Ada Lovelace, Alan Turing<br class="ltx_break"><span class="ltx_text ltx_font_bold">Somewhere</span>
</span></span></div>
<section id="S1" class="ltx_section"><h2 class="ltx_title ltx_title_section"><span class="ltx_tag ltx_tag_section">1 </span>Introduction</h2>
<div id="S1.p1" class="ltx_para"><p class="ltx_p">{BODY} With <math alttext="x^{{2}}" class="ltx_Math" display="inline"><semantics><msup><mi>x</mi><mn>2</mn></msup></semantics></math>.</p></div>
<figure id="S1.F1" class="ltx_figure"><img src="figures/photo.png" class="ltx_graphics">
<figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_figure">Figure 1: </span>A photo.</figcaption></figure>
<figure id="S1.F2" class="ltx_figure"><span class="ltx_text pr_skipped_drawing"></span>
<figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_figure">Figure 2: </span>A plot drawn in TikZ.</figcaption></figure>
</section></article></body></html>"""

FAKE_LATEXMLC = """
import sys
from pathlib import Path
args = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
assert Path(sys.argv[-1]).is_file(), "the main .tex is passed relative to the source folder"
assert any(a.startswith("--path=") and a.endswith("bindings") for a in sys.argv), "our bindings come first"
dest = Path(args["dest"])
dest.parent.mkdir(parents=True, exist_ok=True)
(dest.parent / "figures").mkdir(exist_ok=True)
(dest.parent / "figures" / "photo.png").write_bytes(Path("figures/photo.png").read_bytes())
dest.write_text(Path(sys.argv[0]).with_name("out.html").read_text(encoding="utf-8"), encoding="utf-8")
Path(args["log"]).write_text("Conversion complete: 2 warnings; 1 error (See latexml.log)\\n")
"""


@pytest.fixture
def mock_arxiv(monkeypatch, tmp_path):
    """No HTML version; abstract page lists v1/v2; the e-print and PDF of v2 exist; fake latexmlc."""
    routes = {
        "https://arxiv.org/abs/2610.00001": httpx.Response(200, text="arXiv:2610.00001v1 ... 2610.00001v2"),
        "https://arxiv.org/e-print/2610.00001v2": httpx.Response(
            200, content=tar_gz({"paper.tex": TEX, "figures/photo.png": PNG})),
        "https://arxiv.org/pdf/2610.00001v2": httpx.Response(200, content=b"%PDF-1.5 fake"),
    }
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return routes.get(str(request.url), httpx.Response(404, text="not found"))

    real_client = httpx.Client
    monkeypatch.setattr(arxiv.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "latexmlc.py").write_text(FAKE_LATEXMLC)
    (tools / "out.html").write_text(LATEXML_OUT, encoding="utf-8")
    monkeypatch.setenv(latex_source.LATEXMLC_ENV, f"{sys.executable} {tools / 'latexmlc.py'}")

    def fake_crops(pdf_path: Path, crop_dir: Path) -> dict:
        assert pdf_path.read_bytes().startswith(b"%PDF")
        crop = crop_dir / "figures" / "p2_1.png"
        crop.parent.mkdir(parents=True, exist_ok=True)
        crop.write_bytes(PNG)
        return {("figure", "2"): crop}

    monkeypatch.setattr(latex_source, "pdf_float_crops", fake_crops)
    return requested


def test_ingest_falls_back_to_latex_source(mock_arxiv, tmp_path):
    papers = tmp_path / "papers"
    paper = ingest_arxiv("https://arxiv.org/pdf/2610.00001", papers)
    assert mock_arxiv[0] == "https://arxiv.org/html/2610.00001"
    assert (paper.paper_id, paper.version, paper.source) == ("2610.00001v2", "v2", "arxiv-latex")
    assert paper.html_url == "https://arxiv.org/abs/2610.00001v2"
    assert paper.title == "A Paper Without HTML"
    assert paper.authors == ["Ada Lovelace", "Alan Turing"]  # the block opened with a blank line
    assert "imagined rollouts" in paper.sections[0].blocks[0].text
    figures = {f.label: f.images for f in paper.figures.values()}
    assert figures == {"Figure 1": ["figures/photo.png"], "Figure 2": ["figures/p2_1.png"]}
    for images in figures.values():
        assert (papers / "2610.00001v2" / images[0]).read_bytes() == PNG
    assert "returned 404" in paper.warnings[0] and "LaTeX source" in paper.warnings[0]
    assert any("1 error" in w for w in paper.warnings)

    mock_arxiv.clear()  # a second ingest reuses the conversion (LaTeXML can take minutes)
    again = ingest_arxiv("arXiv:2610.00001v2", papers)
    assert not any("e-print" in url for url in mock_arxiv)
    assert again.figures.keys() == paper.figures.keys()


def test_ingest_reports_both_failures(mock_arxiv, monkeypatch, tmp_path):
    monkeypatch.delenv(latex_source.LATEXMLC_ENV)
    monkeypatch.setattr(latex_source.shutil, "which", lambda name: None)
    with pytest.raises(ArxivUnreadable, match=r"returned 404.*LaTeXML is not installed.*apt install latexml"):
        ingest_arxiv("2610.00001", tmp_path / "papers")


def test_ingest_without_source(mock_arxiv, tmp_path):
    with pytest.raises(ArxivUnreadable, match=r"e-print/2610\.00009 returned 404"):
        ingest_arxiv("2610.00009", tmp_path / "papers")


# --------------------------------------------------------------------------- LaTeXML 0.8.8 quirks


def test_clean_latex_normalizes_latexml_output():
    from paper_reader.parse_html import clean_latex

    # long alttext is wrapped with "%<newline>": joined, the "%" would comment out the rest
    assert clean_latex("\\hat%\n{r}_{t+1}=r_{\\omega%\n}(s)") == "\\hat{r}_{t+1}=r_{\\omega}(s)"
    # KaTeX rejects braced sized delimiters
    assert clean_latex("\\Big{[}x\\Big{]}+\\bigl{\\{}y\\bigr{\\}}+\\Big{|}z\\Big{\\|}") == \
        "\\Big[x\\Big]+\\bigl\\{y\\bigr\\}+\\Big|z\\Big\\|"
    assert clean_latex("50\\% of x") == "50\\% of x"  # an escaped percent stays


def test_title_drops_thanks_note():
    from paper_reader.parse_html import parse_latexml

    html = LATEXML_OUT.replace(
        "A Paper Without HTML</h1>",
        'A Paper Without HTML<span class="ltx_pubnotes"><span class="ltx_pubnote ltx_role_thanks">'
        '<span class="ltx_note_name">Thanks: </span>Project page: https://example.org</span></span></h1>')
    paper = parse_latexml(html, page_url="", arxiv_id="2610.00001", version="v1", source_url="x")
    assert paper.title == "A Paper Without HTML"
