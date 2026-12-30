from stress import *
import pymupdf as pdf, subprocess, zipfile, tempfile, re

root = Path("../..")
work = root / "var/foundation35"
study = root / "papers/070-ten"
cases = np.load(work / "cases.npz")
data = json.loads((E / "stress.json").read_text())
z = get("groups")
truth = np.load(R / "U.npy", mmap_mode="r")[:, 50 + z["grid"], :10]
for k in cases.files:
    arm = "new" if k == "Sprint33" else "u"
    xx = np.vstack(
        [get(arm + str(i))["BCD" if k == "BCD" else "Full"] for i in range(0, 1200, 30)]
    )
    hit = ((xx - truth) ** 2).sum(-1) <= 25
    whole = hit.all((1, 2))
    assert np.array_equal(whole, cases[k][:, 0])
    assert whole.sum() == data[k]["complete"]
    assert np.isclose(hit.mean() * 100, data[k]["named"])
    assert np.all(cases[k][:, 0] <= cases[k][:, 1])
    assert sum(data["first_bins"][cases.files.index(k)]) == 1200
    assert np.isclose(cases[k][:, 5].sum() / 4800, data[k]["idf1"])
    if k != "Full":
        assert (
            data[k]["paired"]["gain"] - data[k]["paired"]["loss"]
            == data["Full"]["complete"] - whole.sum()
        )
print("Verified nested outcomes, 480000 points per arm, repairs and IDF1")
assert len(list(csv.DictReader(open(E / "pending.csv")))) == 213
assert json.loads((E / "inventory.json").read_text())["processed"] == 0
for f, h in json.loads((study / "evidence.json").read_text()).items():
    assert sha(root / f) == h, f
for name in re.findall(r"\]\(([^)]+)\)", Path("REGISTER.md").read_text()):
    assert Path(name).exists(), name
media = json.loads(
    subprocess.check_output(
        [
            "ffprobe",
            "-loglevel",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(E / "synthetic.mp4"),
        ]
    )
)["streams"]
assert (
    len(media) == 1
    and float(media[0]["duration"]) == 8
    and int(media[0]["nb_frames"]) == 200
)
prev = pdf.open()
prev.new_page(width=1000, height=680)
for folder in [study, root / "world_model/paper"]:
    doc = pdf.open(folder / "main.pdf")
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(folder / "source.zip") as z:
            z.extractall(tmp)
        out = subprocess.run(
            ["tectonic", "--only-cached", "main.tex"],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=True,
        )
        assert not re.search(
            "warning:|undefined|overfull|error:", out.stderr + out.stdout, re.I
        ), out.stderr
        assert len(pdf.open(Path(tmp) / "main.pdf")) == len(doc)
    for p in doc:
        txt = p.get_text()
        assert txt.strip() and "??" not in txt and "\ufffd" not in txt
        assert all(
            a >= 0 and b >= 0 and c <= p.rect.width and d <= p.rect.height
            for a, b, c, d, *_ in p.get_text("words")
        )
        if folder == study or p.number == len(doc) - 1:
            i = p.number if folder == study else 6
            a = i % 4 * 250
            b = i // 4 * 340
            prev[0].show_pdf_page(pdf.Rect(a, b, a + 250, b + 330), doc, p.number)
    text = " ".join(p.get_text() for p in doc)
    for k in cases.files:
        for field in (
            ["whole", "pair", "named", "long", "idf1", "rmse", "drift"]
            if folder == study
            else ["whole"]
        ):
            assert f"{data[k][field]:.2f}" in text
    print(
        folder, len(doc), "pages rebuilt, numeric claims, text, links and bounds passed"
    )
prev[0].get_pixmap().save(work / "layout.png")
