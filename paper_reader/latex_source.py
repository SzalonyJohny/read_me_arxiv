"""Fallback for papers arXiv has no HTML for: fetch the LaTeX source (e-print) and convert it locally
with LaTeXML, the converter arXiv's own HTML comes from, so the result goes through parse_latexml.

The converter is `latexmlc` (Debian/Ubuntu: `sudo apt install latexml`), or the command in the
PAPER_READER_LATEXMLC environment variable (e.g. a wrapper that runs it in a container). It is run
with the source folder as its working directory and relative paths only.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from bs4 import BeautifulSoup, Tag

LATEXMLC_ENV = "PAPER_READER_LATEXMLC"
CONVERT_TIMEOUT_S = 600  # LaTeXML takes ~1-5 min for a typical paper; tikz/pgfplots-heavy ones longer
MAX_SOURCE_BYTES = 200 * 2**20
OUT_DIR = "html"  # inside the work dir, next to the unpacked "source"
OUT_NAME = "index.html"
BINDINGS = Path(__file__).with_name("latexml_bindings")  # our .ltxml overrides, searched first

# Raised LaTeXML limits and the options arXiv's ar5iv uses: nobibtex reads the submitted .bbl,
# localrawstyles loads the paper's own .sty files (conference styles) that have no LaTeXML binding.
_PRELOADS = (
    ("[nobibtex,ids,localrawstyles,mathlexemes,magnify=1.8,zoomout=1.8,tokenlimit=249999999,"
     "iflimit=3599999,absorblimit=1299999,pushbacklimit=599999]latexml.sty"),
    "paper_reader.sty",  # latexml_bindings/paper_reader.sty.ltxml
)


class ArxivSourceUnavailable(RuntimeError):
    """The paper has no usable LaTeX source, or it could not be converted."""


def latexmlc_command() -> list[str] | None:
    """The converter command, or None when neither PAPER_READER_LATEXMLC nor `latexmlc` is available."""
    if os.environ.get(LATEXMLC_ENV):
        return shlex.split(os.environ[LATEXMLC_ENV])
    found = shutil.which("latexmlc")
    return [found] if found else None


def fetch_source(client: httpx.Client, arxiv_id: str, version: str | None) -> bytes:
    """The e-print as arXiv serves it: a gzipped tar, a gzipped single .tex, or a PDF (no source)."""
    url = f"https://arxiv.org/e-print/{arxiv_id}{version or ''}"
    response = client.get(url)
    if response.status_code in (403, 404, 410):
        raise ArxivSourceUnavailable(f"{url} returned {response.status_code} (the authors withheld the source?)")
    response.raise_for_status()
    if len(response.content) > MAX_SOURCE_BYTES:
        raise ArxivSourceUnavailable(f"the source is larger than {MAX_SOURCE_BYTES // 2**20} MB")
    return response.content


def latest_version(client: httpx.Client, arxiv_id: str) -> str | None:
    """The newest "vN" listed on the abstract page (None if it cannot be read)."""
    try:
        response = client.get(f"https://arxiv.org/abs/{arxiv_id}")
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    versions = [int(v) for v in re.findall(re.escape(arxiv_id) + r"v(\d+)", response.text)]
    return f"v{max(versions)}" if versions else None


def unpack(data: bytes, dest: Path) -> None:
    """Unpack an e-print into dest (a tar, gzipped or not, or one gzipped .tex)."""
    if data.startswith(b"%PDF"):
        raise ArxivSourceUnavailable("arXiv only has the PDF of this paper (no LaTeX source)")
    dest.mkdir(parents=True, exist_ok=True)
    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    try:
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            tar.extractall(dest, filter="data")  # refuses absolute paths, "..", links out of dest
        return
    except tarfile.FilterError as exc:
        raise ArxivSourceUnavailable(f"unsafe path in the source archive: {exc}") from exc
    except tarfile.ReadError:
        pass
    if raw.startswith(b"%PDF"):
        raise ArxivSourceUnavailable("arXiv only has the PDF of this paper (no LaTeX source)")
    if b"\\documentclass" not in raw and b"\\begin{document}" not in raw:
        raise ArxivSourceUnavailable("the e-print is neither a tar archive nor a LaTeX file")
    (dest / "main.tex").write_bytes(raw)


def find_main_tex(src: Path) -> Path:
    """The top-level .tex: arXiv's 00README.json says so when present, else the file that has
    \\documentclass and \\begin{document} (preferring a conventional name, then the largest)."""
    readme = src / "00README.json"
    if readme.is_file():
        try:
            for entry in json.loads(readme.read_text(encoding="utf-8")).get("sources", []):
                if entry.get("usage") == "toplevel" and (src / entry.get("filename", "")).is_file():
                    return src / entry["filename"]
        except (ValueError, AttributeError):
            pass
    candidates = []
    for path in sorted(src.rglob("*.tex")):
        text = path.read_text(encoding="utf-8", errors="replace")
        body = re.sub(r"(?<!\\)%.*", "", text)  # ignore commented-out lines
        if re.search(r"\\documentclass", body) and re.search(r"\\begin\s*\{document\}", body):
            candidates.append(path)
    if not candidates:
        raise ArxivSourceUnavailable("no .tex file with \\documentclass and \\begin{document} in the source")
    preferred = [p for p in candidates if p.stem.lower() in {"main", "paper", "ms", "manuscript", "article", "root"}]
    return min(preferred or candidates, key=lambda p: (len(p.relative_to(src).parts), -p.stat().st_size))


def convert(main_tex: Path, out_dir: Path, *, timeout: int = CONVERT_TIMEOUT_S) -> str:
    """Run LaTeXML on main_tex; returns the HTML. Images land in out_dir next to index.html."""
    command = latexmlc_command()
    if command is None:
        raise ArxivSourceUnavailable(
            "LaTeXML is not installed: install it (Debian/Ubuntu: `sudo apt install latexml`) "
            f"or set {LATEXMLC_ENV} to a latexmlc command"
        )
    src = main_tex.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_out = Path(os.path.relpath(out_dir, src))
    # Copied next to the output, so that a containerised latexmlc that mounts the work dir sees them.
    bindings = out_dir.parent / "bindings"
    shutil.copytree(BINDINGS, bindings, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    log = out_dir / "latexml.log"
    args = [
        *command,
        "--format=html5", "--pmml", "--mathtex", "--nodefaultresources", "--noinvisibletimes",
        f"--timeout={timeout}", *(f"--preload={p}" for p in _PRELOADS),
        f"--path={Path(os.path.relpath(bindings, src))}", "--path=.",
        f"--dest={rel_out / OUT_NAME}", f"--log={rel_out / log.name}",
        main_tex.name,
    ]
    try:
        result = subprocess.run(args, cwd=src, capture_output=True, text=True,
                                timeout=timeout + 60, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ArxivSourceUnavailable(f"LaTeXML did not finish within {timeout + 60} s") from exc
    except OSError as exc:
        raise ArxivSourceUnavailable(f"could not run LaTeXML ({' '.join(command)}): {exc}") from exc
    html_path = out_dir / OUT_NAME
    if not html_path.is_file():
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-8:]
        raise ArxivSourceUnavailable(f"LaTeXML failed (exit {result.returncode}): " + " | ".join(tail))
    return html_path.read_text(encoding="utf-8")


def conversion_status(out_dir: Path) -> str:
    """LaTeXML's closing status line ("Conversion complete: 3 warnings; 1 error"), or ""."""
    log = out_dir / "latexml.log"
    if not log.is_file():
        return ""
    lines = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if "Conversion complete" in ln]
    return lines[-1].strip() if lines else ""


# --------------------------------------------------------------------------- drawings from the PDF


def _own_caption_number(fig: Tag) -> str | None:
    """"3" from the figure's own caption tag "Figure 3: " (None for unnumbered / subfigures "(a)")."""
    caption = next((c for c in fig.find_all("figcaption") if c.find_parent("figure") is fig), None)
    tag = caption.find(class_="ltx_tag") if caption else None
    match = re.search(r"([A-Z]?\d+(?:\.\d+)*)\s*:?\s*$", tag.get_text().strip()) if tag else None
    return match.group(1) if match else None


def _float_kind(fig: Tag) -> str:
    return "table" if "ltx_table" in (fig.get("class") or []) else "figure"


def drawing_floats(soup: BeautifulSoup) -> list[tuple[Tag, str, str | None]]:
    """(float, kind, number) of the numbered floats that hold a skipped drawing (outermost float
    with a number, so a subfigure's drawing counts for its parent figure)."""
    found: list[tuple[Tag, str, str | None]] = []
    for marker in soup.select(".pr_skipped_drawing"):
        fig = marker.find_parent("figure")
        numbered = None
        while fig is not None:
            if _own_caption_number(fig):
                numbered = fig
            fig = fig.find_parent("figure")
        if numbered is None:
            continue  # a drawing in running text (an icon) or in an unnumbered float
        if all(numbered is not f for f, _, _ in found):
            found.append((numbered, _float_kind(numbered), _own_caption_number(numbered)))
    return found


def pdf_float_crops(pdf_path: Path, crop_dir: Path) -> dict[tuple[str, str], Path]:
    """(kind, number) -> crop of that figure/table in the PDF, by the text layer's caption pairing."""
    from .pdf.assemble import _caption_parts, _pair_captions
    from .pdf.text_layer import extract_text_layer

    elements = extract_text_layer(pdf_path, crop_dir)
    crops: dict[tuple[str, str], Path] = {}
    for float_index, caption_index in _pair_captions(elements).items():
        kind, number, _, _ = _caption_parts(elements[caption_index].text)
        image = elements[float_index].image
        if number and image and kind in ("figure", "table"):
            crops.setdefault((kind, number), crop_dir / image)
    return crops


def fill_drawings(html: str, out_dir: Path, crops: dict[tuple[str, str], Path]) -> tuple[str, list[str]]:
    """Put the PDF crop into each float whose drawing was skipped (replacing the images salvaged from
    the drawing, which lack its overlays). Returns (html, labels of floats left without a crop)."""
    soup = BeautifulSoup(html, "lxml")
    missing = []
    for fig, kind, number in drawing_floats(soup):
        crop = crops.get((kind, number or ""))
        if crop is None or not crop.is_file():
            if not fig.find(["img", "table"]):
                missing.append(f"{kind.capitalize()} {number}")
            continue
        for el in fig.find_all(["img", "svg", "object"]):
            if not el.find_parent("figcaption"):
                el.decompose()
        img = soup.new_tag("img", src=Path(os.path.relpath(crop, out_dir)).as_posix(),
                           alt=f"{kind.capitalize()} {number} (from the arXiv PDF)")
        img["class"] = "ltx_graphics"
        fig.insert(0, img)
    for marker in soup.select(".pr_skipped_drawing"):
        marker.decompose()
    return str(soup), missing


# --------------------------------------------------------------------------- entry point


@dataclass
class LatexConversion:
    html: str  # LaTeXML HTML, drawings filled in from the PDF where possible
    version: str | None
    out_dir: Path  # image src in `html` are relative to this folder
    warnings: list[str] = field(default_factory=list)


def _fresh(out_dir: Path) -> bool:
    """A finished conversion newer than our bindings (they change what LaTeXML produces)."""
    html = out_dir / OUT_NAME
    if not html.is_file():
        return False
    newest_binding = max(f.stat().st_mtime for f in BINDINGS.glob("*.ltxml"))
    return html.stat().st_mtime > newest_binding and "Conversion complete" in conversion_status(out_dir)


def convert_arxiv_source(client: httpx.Client, arxiv_id: str, version: str | None, papers_root: Path,
                         *, progress=lambda message: None) -> LatexConversion:
    """e-print -> LaTeXML HTML, in papers_root/<paper_id>/latex/. A finished conversion of the same
    version is reused, since LaTeXML can take minutes."""
    version = version or latest_version(client, arxiv_id)
    work = papers_root / f"{arxiv_id}{version or ''}".replace("/", "_") / "latex"
    out_dir = work / OUT_DIR
    warnings: list[str] = []
    if _fresh(out_dir):
        html = (out_dir / OUT_NAME).read_text(encoding="utf-8")
    else:
        progress(f"Downloading the LaTeX source of {arxiv_id}{version or ''}")
        data = fetch_source(client, arxiv_id, version)
        src = work / "source"
        for old in (src, out_dir):
            if old.exists():
                shutil.rmtree(old)
        unpack(data, src)
        main_tex = find_main_tex(src)
        progress(f"Converting {main_tex.relative_to(src)} with LaTeXML")
        html = convert(main_tex, out_dir)
    status = conversion_status(out_dir)
    if re.search(r"\d+ (errors?|fatal)", status):
        warnings.append(f"LaTeXML: {status}")

    if drawing_floats(BeautifulSoup(html, "lxml")):
        progress("Taking the figures drawn in LaTeX (TikZ/pgfplots) from the arXiv PDF")
        try:
            pdf_path = work / "paper.pdf"
            if not pdf_path.is_file():
                response = client.get(f"https://arxiv.org/pdf/{arxiv_id}{version or ''}")
                response.raise_for_status()
                if not response.content.startswith(b"%PDF"):
                    raise ValueError("the PDF link did not return a PDF")
                pdf_path.write_bytes(response.content)
            crops = pdf_float_crops(pdf_path, out_dir / "pdf")
        except Exception as exc:  # noqa: BLE001 - figures are optional, the text is what matters
            crops = {}
            warnings.append(f"Could not crop the drawn figures from the arXiv PDF: {exc}")
        html, missing = fill_drawings(html, out_dir, crops)
        if missing:
            warnings.append(f"Drawn in LaTeX and not found in the PDF, shown as caption only: {', '.join(missing)}")
    return LatexConversion(html=html, version=version, out_dir=out_dir, warnings=warnings)
