"""Raw-log download: skipped when the files are present, checked against Loghub's MD5, unpacked safely."""
import hashlib
import io
import tarfile
import zipfile
from unittest.mock import Mock

import pytest

from tools import download_data as dd


def _tar_gz(path, members):
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def _fake_download(build):
    def download(file_id, dest):
        build(dest)
        return True
    return Mock(side_effect=download)


OS_FILES = {n: b"x\n" for n in ("openstack_normal1.log", "openstack_normal2.log", "openstack_abnormal.log",
                               "anomaly_labels.txt")}


def test_present_raw_files_are_not_downloaded(tmp_path, monkeypatch):
    for name in OS_FILES:
        (tmp_path / name).write_text("x")
    monkeypatch.setattr(dd, "gdrive_download", Mock(side_effect=AssertionError("must not download")))
    assert dd.fetch_raw("os", tmp_path)


def test_hdfs_labels_may_sit_in_preprocessed(tmp_path):
    (tmp_path / "preprocessed").mkdir()
    (tmp_path / "HDFS.log").write_text("x")
    assert dd.missing_files("hdfs", tmp_path) == ["anomaly_label.csv"]
    (tmp_path / "preprocessed" / "anomaly_label.csv").write_text("x")
    assert dd.missing_files("hdfs", tmp_path) == []


def test_download_is_checked_unpacked_and_removed(tmp_path, monkeypatch):
    built = tmp_path / "built.tar.gz"
    _tar_gz(built, OS_FILES)
    data = built.read_bytes()
    raw = tmp_path / "raw"
    monkeypatch.setattr(dd, "ensure_gdown", Mock())
    monkeypatch.setattr(dd, "gdrive_download", _fake_download(lambda dest: dest.write_bytes(data)))
    # A file other than Loghub's release is refused.
    assert not dd.fetch_raw("os", raw)
    assert dd.missing_files("os", raw) == list(OS_FILES) and not (raw / "OpenStack.tar.gz").exists()

    monkeypatch.setitem(dd.RAW["os"], "md5", hashlib.md5(data).hexdigest())
    assert dd.fetch_raw("os", raw)
    assert dd.missing_files("os", raw) == [] and not (raw / "OpenStack.tar.gz").exists()


def test_zip_keeps_its_layout(tmp_path):
    archive = tmp_path / "HDFS_v1.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("HDFS.log", "x\n")
        zf.writestr("preprocessed/anomaly_label.csv", "BlockId,Label\n")
    dd.unpack(archive, tmp_path / "raw")
    assert dd.missing_files("hdfs", tmp_path / "raw") == []


def test_unsafe_member_paths_are_refused(tmp_path):
    archive = tmp_path / "OpenStack.tar.gz"
    _tar_gz(archive, {"../outside.log": b"x"})
    with pytest.raises(ValueError):
        dd.unpack(archive, tmp_path / "raw")
    assert not (tmp_path / "outside.log").exists()
