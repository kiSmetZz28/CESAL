"""Prepared-model download: skipped when the models are in place, MD5-checked, unpacked into this seed only."""
import hashlib
import zipfile
from unittest.mock import Mock

from tools import download_models as dm

BAT = {f"checkpoints/bat/hdfs/s44/HDFS_e{i}_k3_l3_b32_checkpoint.pth": b"w%d" % i for i in range(81)}
BAT["outputs/hdfs/s44/thresholds_cloud.yaml"] = b"models: []\n"


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path.read_bytes()


def _write(root, members):
    for name, data in members.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)


def test_models_in_place_are_not_downloaded(tmp_path, monkeypatch):
    _write(tmp_path, BAT)
    monkeypatch.setattr(dm, "gdrive_download", Mock(side_effect=AssertionError("must not download")))
    assert dm.fetch_models("hdfs", 44, "bat", tmp_path)


def test_download_is_checked_unpacked_and_removed(tmp_path, monkeypatch):
    data = _zip(tmp_path / "built.zip", BAT)
    root = tmp_path / "root"
    monkeypatch.setattr(dm, "ensure_gdown", Mock())
    monkeypatch.setattr(dm, "gdrive_download", Mock(side_effect=lambda fid, dest: dest.write_bytes(data) or True))
    name, file_id, _ = dm.MODELS[("hdfs", 44, "bat")]
    # A file with another checksum is refused and deleted.
    monkeypatch.setitem(dm.MODELS, ("hdfs", 44, "bat"), (name, file_id, "0" * 32))
    assert not dm.fetch_models("hdfs", 44, "bat", root)
    assert not dm.present("hdfs", 44, "bat", root) and not (root / "checkpoints" / name).exists()

    monkeypatch.setitem(dm.MODELS, ("hdfs", 44, "bat"), (name, file_id, hashlib.md5(data).hexdigest()))
    assert dm.fetch_models("hdfs", 44, "bat", root)
    assert (root / "outputs/hdfs/s44/thresholds_cloud.yaml").read_bytes() == BAT["outputs/hdfs/s44/thresholds_cloud.yaml"]
    assert not (root / "checkpoints" / name).exists()


def test_same_files_are_kept_and_different_ones_stop(tmp_path):
    archive = tmp_path / "models.zip"
    _zip(archive, BAT)
    root = tmp_path / "root"
    first = "checkpoints/bat/hdfs/s44/HDFS_e0_k3_l3_b32_checkpoint.pth"
    _write(root, {first: BAT[first]})
    assert dm.unpack(archive, "hdfs", 44, root)
    assert dm.present("hdfs", 44, "bat", root)

    (root / first).write_bytes(b"retrained")
    (root / "outputs/hdfs/s44/thresholds_cloud.yaml").unlink()
    assert not dm.unpack(archive, "hdfs", 44, root)
    assert (root / first).read_bytes() == b"retrained"
    assert not (root / "outputs/hdfs/s44/thresholds_cloud.yaml").exists()


def test_members_of_another_seed_are_refused(tmp_path):
    archive = tmp_path / "models.zip"
    _zip(archive, {"checkpoints/bat/hdfs/s62/HDFS_e3_k3_l3_b32_checkpoint.pth": b"w", "../outside": b"x"})
    assert not dm.unpack(archive, "hdfs", 44, tmp_path / "root")
    assert not (tmp_path / "root").exists() and not (tmp_path / "outside").exists()


def test_every_reported_seed_has_both_kinds():
    assert {(d, s) for d, s, _ in dm.MODELS} == {("os", s) for s in (59, 82, 11, 67, 80)} | {("hdfs", 44)}
    assert all((d, s, k) in dm.MODELS for d, s, _ in dm.MODELS for k in dm.KINDS)
