import csv
import numpy as np
from tests._export_tiny import export_tiny
from terranova.cli import main


def _csv(path, rows, header):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def test_cli_embed_predict_adapt(tmp_path):
    w = export_tiny(tmp_path / "w")
    pts = tmp_path / "pts.csv"; _csv(pts, [[10.0, 45.0, 2000], [-100.0, -20.0, 2010], [0.0, 0.0, 2020], [30.0, 30.0, 2015], [100.0, 10.0, 1995]], ["lon", "lat", "year"])
    assert main(["embed", "--weights", str(w), "--device", "cpu", "--coords", str(pts), "--out", str(tmp_path / "e.npy")]) == 0
    assert np.load(tmp_path / "e.npy").shape == (5, 16)
    assert main(["predict", "--weights", str(w), "--device", "cpu", "--task", "g0", "--coords", str(pts), "--out", str(tmp_path / "p.csv")]) == 0
    rows = list(csv.DictReader(open(tmp_path / "p.csv")))
    assert len(rows) == 5 and {"mean", "sigma", "lon", "lat", "year"} <= set(rows[0])
    tr = tmp_path / "tr.csv"; _csv(tr, [[10.0, 45.0, 2000, 1.0], [-100.0, -20.0, 2010, 2.0], [0.0, 0.0, 2020, 0.5], [30.0, 30.0, 2015, 1.5], [100.0, 10.0, 1995, 0.7]], ["lon", "lat", "year", "value"])
    assert main(["adapt", "--weights", str(w), "--device", "cpu", "--name", "toy", "--train", str(tr), "--predict", str(pts),
                 "--mode", "task_row", "--steps", "2", "--calibrate", str(tr), "--save", str(tmp_path / "toy.tn"),
                 "--out", str(tmp_path / "a.csv")]) == 0
    rows = list(csv.DictReader(open(tmp_path / "a.csv")))
    assert len(rows) == 5 and {"mean", "sigma", "lower90", "upper90"} <= set(rows[0])
    assert (tmp_path / "toy.tn").exists() and (tmp_path / "toy.tn.json").exists()
    ctry = tmp_path / "c.csv"; _csv(ctry, [["ITA", 2000], ["KEN", 2020]], ["iso3", "year"])
    assert main(["predict", "--weights", str(w), "--device", "cpu", "--task", "c0", "--countries", str(ctry), "--out", str(tmp_path / "pc.csv")]) == 0
