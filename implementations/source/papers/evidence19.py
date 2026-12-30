from pathlib import Path
import csv, hashlib, json, shutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build():
    d = Path(__file__).resolve().parent / "009-tracking"
    tables = d / "tables"
    parts = sorted(tables.glob("*"))
    (d / "evidence.json").write_text(
        json.dumps(
            {
                "papers/009-tracking/tables/"
                + x.name: hashlib.sha256(x.read_bytes()).hexdigest()
                for x in parts
            },
            indent=2,
        )
    )
    (d / "materials/experimental_log.md").write_text(
        "# V19 • Frozen development tables\n\n"
        + "\n".join(
            "## " + p.stem + "\n\n```\n" + p.read_text() + "\n```\n" for p in parts
        )
    )

    def rows(k):
        return list(csv.DictReader((tables / (k + ".csv")).open()))

    a = [
        r for r in rows("scores") if r["group"] == "All" and r["model"].startswith("v")
    ]
    assert [int(r["hits"]) for r in a] == [30423, 30948, 30911, 32673, 33038, 32951]
    assert all(r["success"] == "5" for r in a)
    (d / "comparison.tex").write_text(
        "\n".join(
            " & ".join(
                [
                    r["model"].upper(),
                    r["started"],
                    r["success"],
                    r["hits"],
                    r["issued"],
                    *["%.2f" % float(r[k]) for k in ["recall_pct", "precision_pct"]],
                ]
            )
            + chr(92) * 2
            for r in a
        )
    )

    def done(name):
        plt.tight_layout()
        plt.savefig(d / (name + ".pdf"), metadata={"CreationDate": None})
        plt.savefig(d / "materials/figures" / (name + ".png"), dpi=150)
        plt.close()

    fig, ax = plt.subplots(figsize=(6.2, 2.55))
    z = [
        r
        for r in rows("scores")
        if r["group"] == "All" and r["model"] in ["C", "F", "M", "I", "CIM", "v19"]
    ]
    y = [int(r["hits"]) - 33038 for r in z]
    ax.barh(
        [r["model"].upper() for r in z],
        y,
        color=["#19756f" if v > 0 else "#b54c34" for v in y],
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Change in correct player samples relative to V18")
    done("forest")
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    for m, c in [("hold", "#ab4223"), ("bridge", "#162d49"), ("learned", "#00786b")]:
        z = [r for r in rows("motion19") if r["model"] == m and int(r["n"])]
        ax.plot(
            [int(r["mask"]) for r in z],
            [float(r["hit"]) * 100 for r in z],
            label=m,
            marker="o",
            color=c,
        )
    ax.set(
        xlabel="Masked observations at roughly 5 Hz",
        ylabel="Within five feet (%)",
        ylim=(-2, 105),
    )
    ax.legend(frameon=False)
    done("diagnostic")


if __name__ == "__main__":
    build()
