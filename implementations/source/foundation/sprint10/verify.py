from sim import *
import pymupdf as pdf, zipfile, re, subprocess

base = Path("../../papers/039-synthetic")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for p in sorted(O.glob("*.npz")):
    a = np.load(p)
    b = np.load(O / "recheck" / p.name)
    assert a.files == b.files and all(
        np.array_equal(a[k], b[k], equal_nan=True) for k in a.files
    ), p
    print("Matched", p.name)
for f in ("simulation", "diagnostics"):
    assert json.loads(Path("evidence/" + f + ".json").read_text()) == json.loads(
        (O / f"recheck/evidence/{f}.json").read_text()
    )
for f in ("Reconstruction", "Forecast"):
    d = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                f"evidence/{f}.mp4",
            ]
        )
    )["streams"]
    assert (
        len(d) == 1 and float(d[0]["duration"]) == 16 and int(d[0]["nb_frames"]) == 400
    )
    print(f, "400 frames, 16 s, silent")
for k in ("world", "build"):
    assert not re.search(
        "warning:|undefined|overfull|error:",
        Path("evidence/" + k + ".log").read_text(),
        re.I,
    )
preview = pdf.open()
page = preview.new_page(width=1000, height=680)
for folder in [base, Path("../../world_model/paper")]:
    doc = pdf.open(folder / "main.pdf")
    for p in doc:
        assert (
            p.get_text().strip()
            and "??" not in p.get_text()
            and "\ufffd" not in p.get_text()
        )
        assert all(
            x >= 0 and y >= 0 and xx <= p.rect.width and yy <= p.rect.height
            for x, y, xx, yy, *_ in p.get_text("words")
        )
        if folder == base or p.number == len(doc) - 1:
            i = p.number if folder == base else 7
            x = 250 * (i % 4)
            y = 340 * (i // 4)
            page.show_pdf_page(pdf.Rect(x, y, x + 250, y + 340), doc, p.number)
    text = " ".join(p.get_text() for p in doc)
    for v in ("10.471", "10.469", "5.530", "5.511", "71.7"):
        assert v in text, v
    print(folder, len(doc), "pages verified")
preview[0].get_pixmap().save(str(O / "layout.png"))
for path, digest in json.loads((base / "evidence.json").read_text()).items():
    assert sha(Path("../..") / path) == digest
for p in re.findall(r"\]\(([^)]+)\)", Path("REGISTER.md").read_text()):
    assert Path(p).exists(), p
print("Evidence links and source digests verified")
