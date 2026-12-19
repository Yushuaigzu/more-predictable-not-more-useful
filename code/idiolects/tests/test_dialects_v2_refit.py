"""Small fixtures cover duplicate-handling and the numeric comparison only."""
import pytest

from dialects_v2 import refit


def test_archived_identical_duplicates_are_explicit():
    raw = b"row,col,value\nT1,odds,0.87\nT1,odds,0.87\n"
    keys, repeats = refit.cells(raw, archived=True)
    assert keys == {("T1","odds"): "0.87"}
    assert repeats == [["T1", "odds"]]
    with pytest.raises(ValueError, match="duplicated"):
        refit.cells(raw)
    with pytest.raises(ValueError, match="Conflicting"):
        refit.cells(raw+b"T1,odds,0.88\n", archived=True)


def test_refit_never_silently_accepts_result_changes():
    base = b"task,p,equivalent\nalfworld,0.1,FALSE\n"
    new = b"task,p,equivalent\nalfworld,0.01,TRUE\n"
    change = refit.difference(base, new)
    assert change["max_abs_change"]["p"] == pytest.approx(.09)
    assert change["other_changes"] == [["alfworld", "equivalent", "FALSE", "TRUE"]]
    with pytest.raises(ValueError, match="Task mismatch"):
        refit.difference(base, new+b"alfworld,0.01,TRUE\n")


def test_inventory_marks_absent_tables_and_does_not_double_count(tmp_path):
    from zipfile import ZipFile
    from dialects_v2 import tables, worker
    raw = b"row,col,value\nT1,odds,0.87\nT1,odds,0.87\n"
    with ZipFile(tmp_path/"v1.zip", "w") as z:
        z.writestr(refit.audit.RESULT+"cells/T09.csv", raw)
        z.writestr("unrelated.csv", raw)
        inventory = refit.inventory(z)
    assert inventory["rows"]==2 and inventory["unique_keys"]==1
    assert "T28" in inventory["absent"] and "T09" not in inventory["absent"]
    worker.save(tmp_path/"table_inventory.json", inventory)
    worker.save(tmp_path/"audit.json", dict(source_sha256=refit.audit.SERVER))
    report = tables.replication(tmp_path)
    assert report[0][1][1] == ["T09", 2, 1, 1, 0]
    worker.save(tmp_path/"audit.json", dict(source_sha256="x"))
    with pytest.raises(ValueError, match="Wrong V1"):
        tables.replication(tmp_path)
