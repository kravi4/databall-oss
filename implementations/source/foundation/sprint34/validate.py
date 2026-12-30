import pymupdf as pdf, hashlib, json, subprocess, zipfile, re, tempfile
from pathlib import Path

sha = lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
root = Path("../..")
s = root / "papers/067-camera-u"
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
    for num in ("77.33", "98.67", "1.40"):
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
prev[0].get_pixmap().save("../../var/foundation34/layout.png")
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
for item in ("lock",):
    subprocess.run(
        ["shasum", "-a", "256", "-c", "evidence/" + item + ".sha256"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
print("All frozen plan, model, study and link checks passed")
arms = json.loads(Path("evidence/results.json").read_text())
assert arms["Full"]["camera"] == "BC" == arms["BCD"]["camera"] == arms["BCE"]["camera"]
assert arms["Sprint33"]["camera"] == "F"
paper = " ".join(page.get_text() for page in pdf.open(s / "main.pdf"))
for tag in ["Sprint33", "Local", "BCD", "Full", "C", "B"]:
    row = arms[tag]
    for number in [row["whole"], row["named"], row["rmse"]]:
        assert f"{number:.2f}" in paper
from scene import np, R, grid

z = np.load(R / "groups.npz")
y = np.take_along_axis(
    np.load(R / "U.npy", mmap_mode="r")[:, grid + 50], z["ids"][:, None, :, None], 2
)
panel = np.load(R / "panel.npz")
for tag, row in arms.items():
    d = ((panel[tag] - y) ** 2).sum(-1)
    assert d.size == 96000 and (d <= 25).all((1, 2)).sum() == row[
        "success"
    ] == 1200 - sum(row["first"])
    assert abs((d <= 25).mean() * 100 - row["named"]) < 1e-7
    assert abs(d.mean() ** 0.5 - row["rmse"]) < 0.00001
    assert row["success"] == arms["Sprint33"]["success"] + row["repair"] - row["damage"]
    assert np.isclose(np.sort(np.sqrt(d.max((1, 2))))[-120:].mean(), row["tail"])
    gap = np.load(R / "strata.npz")["long"]
    assert np.isclose(100 * (d[gap] <= 25).all((1, 2)).mean(), row["long"])
    if row["camera"]:
        drift = np.load(R / "drift.npz")[row["camera"]]
        assert drift.shape == (1200, 201) and np.isclose(
            (drift > 3).mean() * 100, row["drift"]
        )
        assert row["met"] == (
            row["whole"] > 80
            and row["named"] > 99
            and row["rmse"] < 1.25
            and row["long"] > 75
            and row["drift"] < 1
            and row["tail"] < 10
        )
    else:
        assert row["drift"] is None
frames = json.load(open("evidence/frames.json"))
assert len(set(frames)) == 1200 and all(
    sha(R / f"f{i}") == h for i, h in enumerate(frames)
)
print("Both camera and tail metrics verified, 1200 unique movies verified")

for key in ("outputs", "predictions", "u_forecasts"):
    assert all(
        sha(R / k) == h for k, h in json.load(open("evidence/" + key + ".json")).items()
    )
assert json.load(open("evidence/ready.json"))["denials"] == 756
assert (
    Path("evidence/clips.csv").read_bytes()
    == Path("../sprint28/evidence/clips.csv").read_bytes()
)
for k in ("whole", "named", "rmse", "long", "drift", "tail"):
    assert f"{arms['Full'][k]:.2f}" in paper
print("Six full rates, paired outcomes, exposure and adapter audit passed")
audit=json.loads(Path("evidence/audit.json").read_text())
assert audit["events"]==1200
assert sum(audit["groups"][k] for k in ["short","medium","long"])==1200
assert sum(audit["uncertainty"][str(k)][0] for k in range(4) if str(k) in audit["uncertainty"])==96000
assert audit["oracle"]-audit["missed"]+audit["beyond"]==arms["Full"]["success"]
for mode in ("prior","raw","uncertainty"):
    stats=audit[mode]
    assert stats["all"][0]==96000
    assert all(0<=rate<=1 and size>0 and loss>=0 for n,rate,size,loss in stats.values())
for name,digest in json.load(open("evidence/seal.json")).items():
    assert sha(R/name if name.endswith(("npy","npz")) else Path(name))==digest
with zipfile.ZipFile("clearance.zip") as archive:
    assert archive.testzip() is None
    for k in archive.namelist():
        assert archive.read(k)==(Path("clearance")/k).read_bytes()
print("Scenario seal, camera events, subgroup denominators, path oracle and clearance packet verified")
