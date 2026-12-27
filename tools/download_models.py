"""Download the prepared BAT and Q-BAT models of a dataset from the CESAL Google Drive folder.

Each zip holds one seed's models with the paths of the project root:
  bat   checkpoints/bat/<dataset>/s<seed>/*.pth (81 learners) + outputs/<dataset>/s<seed>/thresholds_cloud.yaml
  qbat  checkpoints/qbat/<dataset>/s<seed>/*.pte (OpenStack: all 81 learners; HDFS: the deployed trio)
        + thresholds_edge.yaml/.json (OpenStack also thresholds_cloud.yaml, the threshold of each .pte)
Each download is checked against its MD5 checksum. Files already in place are kept; a different
file at the same path stops the download.

Usage (from project root):
  python tools/download_models.py os|hdfs [bat|qbat] [SEED ...]
"""

import sys
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.download_data import _safe, md5sum
from tools.setup_executorch import ensure_gdown, gdrive_download

DRIVE_FOLDER = "https://drive.google.com/drive/folders/1a9muVKutsiJWzy-xdrSXqYdiiO0OUG3C"
KINDS = ("bat", "qbat")

# (dataset, seed, kind) -> (zip, Google Drive file id, MD5)
MODELS = {
    ("os", 59, "bat"): ("cesal_bat_os_s59.zip", "1NZ8QOTVYCiXqkIl103QH3ya_UUAHpKPX", "75909b1b809904d0eb3645a2afe80622"),
    ("os", 82, "bat"): ("cesal_bat_os_s82.zip", "11PCOv89IJMeXe_TmhW1wjD7S9S1lUygi", "17c56376960139a0ce5b5a4e1fac1c37"),
    ("os", 11, "bat"): ("cesal_bat_os_s11.zip", "1OerRV1t-ecWntB8czoEPNRMCRRJMzRvs", "506aa4f6acf73677b249b89453d1e6ce"),
    ("os", 67, "bat"): ("cesal_bat_os_s67.zip", "19tHU4n2c_Ig8GYIRvXZimqYJgR9iRlAX", "c3994df0a6fd95ea4022430dcfa9f720"),
    ("os", 80, "bat"): ("cesal_bat_os_s80.zip", "1KUYGk1E3NcqOVI0z7QIIzdZQKux1SDjp", "786ab70495a6e570aa2fba9350b374d2"),
    ("hdfs", 44, "bat"): ("cesal_bat_hdfs_s44.zip", "11m4jD9-91nNTVaulLiL9RIdgCDqWRu7S", "6fd9094179c9eb2363fe8d53caebc081"),
    ("os", 59, "qbat"): ("cesal_qbat_os_s59.zip", "1c8ouO9apZRNmdBVE96kZiVbhqIiJ9UdO", "850f3b6256e9086531f95a6f950f78bc"),
    ("os", 82, "qbat"): ("cesal_qbat_os_s82.zip", "1lU9d1E0ek-NKJtKxB0laro2uehVPDhzI", "51c495896d3569cd2489adda9cde2be4"),
    ("os", 11, "qbat"): ("cesal_qbat_os_s11.zip", "1NQMTJctgstMTFc4R5_aCDkvIzBTRlu_u", "c9bc13c899cc0990e130f32bc962d5b4"),
    ("os", 67, "qbat"): ("cesal_qbat_os_s67.zip", "1gWHLmCdenj6oHnx40BAWKNkCPSHXqXTR", "4ba3627e2582ea54c350fc90b120309b"),
    ("os", 80, "qbat"): ("cesal_qbat_os_s80.zip", "1vPGLOERd15WxDeYyad5W8UE5coq8lxFQ", "eb5c5c5879418e03057860f8d294188a"),
    ("hdfs", 44, "qbat"): ("cesal_qbat_hdfs.zip", "1u9uedZgXN-iDonvPI6uCxY64byFJ2UR5", "b4b524d083dc12f4b9cd3babc68b7165"),
}

NAMES = {"os": "Openstack", "hdfs": "HDFS"}
N_PTE = {"os": 81, "hdfs": 3}


def present(dataset: str, seed: int, kind: str, root: Path = ROOT) -> bool:
    """True when the models of the zip are already in place."""
    out = root / "outputs" / dataset / f"s{seed}"
    if kind == "bat":
        models = list((root / "checkpoints" / "bat" / dataset / f"s{seed}").glob(f"{NAMES[dataset]}_*_checkpoint.pth"))
        return len(models) == 81 and (out / "thresholds_cloud.yaml").is_file()
    models = list((root / "checkpoints" / "qbat" / dataset / f"s{seed}").glob(f"{NAMES[dataset]}_*.pte"))
    return len(models) == N_PTE[dataset] and (out / "thresholds_edge.yaml").is_file()


def _crc(path: Path) -> int:
    crc = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            crc = zlib.crc32(chunk, crc)
    return crc


def unpack(archive: Path, dataset: str, seed: int, root: Path = ROOT) -> bool:
    """Extract the zip into the project root. Every member must belong to this dataset and seed;
    files already in place with the same content are kept, a different one stops the extraction."""
    allowed = (f"checkpoints/bat/{dataset}/s{seed}/", f"checkpoints/qbat/{dataset}/s{seed}/",
               f"outputs/{dataset}/s{seed}/")
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        bad = [m.filename for m in members if not (_safe(m.filename) and m.filename.startswith(allowed))]
        if bad:
            print(f"[download] {archive.name}: unexpected member {bad[0]}", file=sys.stderr)
            return False
        todo, conflicts = [], []
        for m in members:
            target = root / m.filename
            if not target.exists():
                todo.append(m)
            elif target.stat().st_size != m.file_size or _crc(target) != m.CRC:
                conflicts.append(m.filename)
        if conflicts:
            print(f"[download] {len(conflicts)} file(s) of {archive.name} already exist with other content, "
                  f"e.g. {conflicts[0]}. Move them away and run the command again.", file=sys.stderr)
            return False
        for m in todo:
            zf.extract(m, root)
    print(f"[download] {archive.name}: {len(todo)} file(s) written, {len(members) - len(todo)} already in place.")
    return True


def fetch_models(dataset: str, seed: int, kind: str, root: Path = ROOT) -> bool:
    """Make sure one seed's BAT or Q-BAT models are in place; download and unpack them if not."""
    key = (dataset, seed, kind)
    if key not in MODELS:
        seeds = sorted({s for d, s, _ in MODELS if d == dataset})
        print(f"[download] No prepared {kind} models of {dataset} seed {seed} (prepared seeds: "
              f"{', '.join(map(str, seeds))}).", file=sys.stderr)
        return False
    if present(dataset, seed, kind, root):
        print(f"[download] {dataset} seed {seed}: the {kind} models are in place.")
        return True
    name, file_id, md5 = MODELS[key]
    archive = root / "checkpoints" / name   # a zip downloaded by hand can be put here
    if not archive.is_file():
        print(f"[download] {dataset} seed {seed}: downloading {name} from Google Drive …", flush=True)
        ensure_gdown()
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not gdrive_download(file_id, archive):
            print(f"[download] Download failed. Get {name} from {DRIVE_FOLDER}, put it in checkpoints/ "
                  "and run the command again.", file=sys.stderr)
            return False
    digest = md5sum(archive)
    if digest != md5:
        archive.unlink()
        print(f"[download] {name}: MD5 {digest}, expected {md5}: the download is incomplete or a different "
              "file, so it was deleted. Run the command again.", file=sys.stderr)
        return False
    ok = unpack(archive, dataset, seed, root)
    archive.unlink()
    return ok and present(dataset, seed, kind, root)


def main(argv: list) -> int:
    if not argv or argv[0] not in NAMES:
        print("usage: python tools/download_models.py os|hdfs [bat|qbat] [SEED ...]", file=sys.stderr)
        return 1
    dataset, rest = argv[0], argv[1:]
    kinds = [rest.pop(0)] if rest and rest[0] in KINDS else list(KINDS)
    seeds = [int(s) for s in rest] or sorted({s for d, s, _ in MODELS if d == dataset})
    ok = [fetch_models(dataset, seed, kind) for seed in seeds for kind in kinds]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
