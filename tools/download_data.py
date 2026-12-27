"""Download the Loghub raw logs of a dataset into data/<dataset>/raw.

The archives are Loghub's OpenStack.tar.gz and HDFS_v1.zip (Zenodo record 8196385), mirrored in the
CESAL Google Drive folder. Each download is checked against Loghub's published MD5 checksum and
unpacked; nothing is downloaded when the raw files are already in place.

Usage (from project root):
  python tools/download_data.py os|hdfs
"""

import hashlib
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.setup_executorch import ensure_gdown, gdrive_download

DRIVE_FOLDER = "https://drive.google.com/drive/folders/12wRdNl1mCsRojqOptp56MAe6V0XH4UD6"
ZENODO = "https://zenodo.org/records/8196385"

RAW = {
    "os": dict(archive="OpenStack.tar.gz", gdrive="12ooSSh6BfGhF8g57-3HUDBzigPudMwDA",
               md5="66bd42c07837a094d9b0ea2d036b5713", raw_dir=ROOT / "data" / "OpenStack" / "raw",
               files=(("openstack_normal1.log",), ("openstack_normal2.log",), ("openstack_abnormal.log",),
                      ("anomaly_labels.txt",))),
    "hdfs": dict(archive="HDFS_v1.zip", gdrive="1LP0HVE6Oymc6huXkk10YbvjlAeXnEZ7j",
                 md5="76a24b4d9a6164d543fb275f89773260", raw_dir=ROOT / "data" / "HDFS" / "raw",
                 files=(("HDFS.log",), ("anomaly_label.csv", "preprocessed/anomaly_label.csv"))),
}


def missing_files(dataset: str, raw_dir: Path) -> list:
    """The raw files the builder needs that are not in raw_dir (a file may have several places)."""
    return [names[0] for names in RAW[dataset]["files"]
            if not any((raw_dir / name).is_file() for name in names)]


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts


def unpack(archive: Path, raw_dir: Path) -> None:
    """Unpack the archive into raw_dir, keeping its layout (HDFS_v1.zip: HDFS.log, preprocessed/...)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            if not all(_safe(n) for n in zf.namelist()):
                raise ValueError(f"{archive.name}: unexpected member path")
            zf.extractall(raw_dir)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            members = tf.getmembers()
            if not all(_safe(m.name) and (m.isfile() or m.isdir()) for m in members):
                raise ValueError(f"{archive.name}: unexpected member")
            tf.extractall(raw_dir, members=members)


def how_to_get(dataset: str, raw_dir: Path) -> str:
    spec = RAW[dataset]
    unpack_cmd = (f"unzip {spec['archive']} -d {raw_dir}" if spec["archive"].endswith(".zip")
                  else f"tar -xzf {spec['archive']} -C {raw_dir}")
    return (f"Download {spec['archive']} from {DRIVE_FOLDER}\n"
            f"(Loghub's release: {ZENODO}) and unpack it:  {unpack_cmd}")


def fetch_raw(dataset: str, raw_dir: Path = None) -> bool:
    """Make sure data/<dataset>/raw holds the raw logs; download and unpack them if not."""
    spec = RAW[dataset]
    raw_dir = Path(raw_dir or spec["raw_dir"])
    missing = missing_files(dataset, raw_dir)
    if not missing:
        return True
    print(f"[data] Raw logs missing in {raw_dir} ({', '.join(missing)}): downloading {spec['archive']} "
          "from Google Drive …", flush=True)
    ensure_gdown()
    archive = raw_dir / spec["archive"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not gdrive_download(spec["gdrive"], archive):
        print("[data] Download failed. " + how_to_get(dataset, raw_dir), file=sys.stderr)
        return False
    digest = md5sum(archive)
    if digest != spec["md5"]:
        archive.unlink()
        print(f"[data] {archive.name}: MD5 {digest}, expected {spec['md5']} (Loghub's release): the download "
              "is incomplete or a different file, so it was deleted. Run the command again.", file=sys.stderr)
        return False
    print(f"[data] MD5 matches Loghub's release. Unpacking into {raw_dir} …", flush=True)
    unpack(archive, raw_dir)
    archive.unlink()
    missing = missing_files(dataset, raw_dir)
    if missing:
        print(f"[data] {spec['archive']} did not contain {', '.join(missing)}.", file=sys.stderr)
        return False
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in RAW:
        sys.exit("usage: python tools/download_data.py os|hdfs")
    sys.exit(0 if fetch_raw(sys.argv[1]) else 1)
