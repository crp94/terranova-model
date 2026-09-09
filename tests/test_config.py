import json
from terranova.config import ArchConfig


def test_production_defaults():
    c = ArchConfig()
    assert c.location_dim == 256 and c.time_dim == 32 and c.task_dim == 256 and c.country_dim == 64
    assert c.wire_widths == (512, 1024, 2048, 4096, 2048, 1024, 512)
    assert c.n_tasks_trained == 1025 and c.n_tasks_reserved == 256 and c.n_countries == 247
    assert c.year_min == 1900 and c.year_max == 2035


def test_json_round_trip(tmp_path):
    c = ArchConfig.tiny()
    p = tmp_path / "config.json"
    c.to_json(p)
    assert ArchConfig.from_json(p) == c
    assert json.loads(p.read_text())["st_width"] == c.st_width
