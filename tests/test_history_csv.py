import csv

from train_librimix import write_history_csv


def test_write_history_csv_appends_dynamic_fields(tmp_path):
    path = tmp_path / "history.csv"
    rows = [
        {"epoch": 1, "train_loss": 2.0, "dynamic_z": 3.0},
        {"epoch": 2, "train_loss": 1.0, "dynamic_a": 4.0},
    ]

    write_history_csv(path, rows)

    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        written = list(reader)
        fieldnames = reader.fieldnames

    assert fieldnames is not None
    assert fieldnames.index("epoch") < fieldnames.index("dynamic_a")
    assert fieldnames[-2:] == ["dynamic_a", "dynamic_z"]
    assert written[0]["dynamic_z"] == "3.0"
    assert written[1]["dynamic_a"] == "4.0"
