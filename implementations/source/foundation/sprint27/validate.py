import pymupdf as pdf, hashlib, json, subprocess, zipfile, re, tempfile
from pathlib import Path

sha = lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
root = Path("../..")
s = root / "papers/056-initialization"
w = root / "world_model/paper"
prev = pdf.open()
prev.new_page(width=1000, height=1300)
for folder in [s, w]:
    doc = pdf.open(folder / "main.pdf")
    for p in doc:
        text = p.get_text()
        assert text.strip() and "??" not in text and "\ufffd" not in text
        assert all(
            a >= 0 and b >= 0 and c <= p.rect.width and d <= p.rect.height
            for a, b, c, d, *_ in p.get_text("words")
        )
        if folder == s or p.number == len(doc) - 1:
            i = p.number if folder == s else len(pdf.open(s / "main.pdf"))
            a = i % 4 * 250
            b = i // 4 * 325
            prev[0].show_pdf_page(pdf.Rect(a, b, a + 250, b + 325), doc, p.number)
    combined = " ".join(p.get_text() for p in doc)
    for num in ("93.50", "99.66", "89.96"):
        assert num in combined, num
    with zipfile.ZipFile(folder / "source.zip") as z:
        with tempfile.TemporaryDirectory() as tmp:
            z.extractall(tmp)
            o = subprocess.run(
                ["tectonic", "--only-cached", "main.tex"],
                cwd=tmp,
                capture_output=True,
                check=True,
                text=True,
            )
            assert not re.search(
                "warning:|undefined|overfull|error:", o.stderr + o.stdout, re.I
            ), o.stderr
            assert len(pdf.open(Path(tmp) / "main.pdf")) == len(doc)
    print(folder, len(doc), "pages; source clean build, references and bounds OK")
prev[0].get_pixmap().save("../../var/foundation27/layout.png")
assert len(list(Path("evidence").glob("*.mp4"))) == 2
for p in Path("evidence").glob("*.mp4"):
    stream = json.loads(
        subprocess.check_output(
            ["ffprobe", "-loglevel", "error", "-show_streams", "-of", "json", str(p)]
        )
    )["streams"]
    assert (
        len(stream) == 1
        and float(stream[0]["duration"]) == 16
        and int(stream[0]["nb_frames"]) == 400
    )
    print(p, 400)
for k, v in json.loads((s / "evidence.json").read_text()).items():
    assert sha(root / k) == v
for k in re.findall(r"\]\(([^)]+)\)", Path("REGISTER.md").read_text()):
    assert Path(k).is_file(), k
for item in ("design","pixel","lock"):
    subprocess.run(
        ["shasum", "-a", "256", "-c", "evidence/" + item + ".sha256"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
print("All frozen plan, model, study and link checks passed")
