"""Build the HDFS detection data (data/HDFS) from the Loghub HDFS_v1 logs.

Input (--raw_dir, default data/HDFS/raw): Loghub's HDFS_v1 files
  HDFS.log                         the raw log, 11,175,629 lines
  preprocessed/anomaly_label.csv   block labels (also accepted next to HDFS.log)
They are in Loghub's HDFS_v1.zip (https://zenodo.org/records/8196385), which `python run.py data hdfs`
downloads and unpacks there (tools/download_data.py).

Steps
  1. Each line of HDFS.log is matched to one of Loghub's 29 HDFS templates (E1..E29) and assigned to
     the block it names. A block's events are its lines in log order; blocks are in the order of their
     first line.
  2. The first 80% of the blocks form the training period: its normal blocks are train.txt; its
     abnormal blocks are left out (training uses normal blocks only). Every later block is in test.txt,
     normal and abnormal mixed, in time order.
  3. Test events whose template never occurs in train.txt become one unknown template, 99.
  4. Each block's events are sorted by template ID (the block's composition).
  5. After each training block that holds the deletion events E21 / E23, a copy of the block
     without them: the same block before its deletion. Blocks near the end of the log end
     before their deletion events, so many test blocks have none.

Output (--out_dir, default data/HDFS)
  train.txt, test.txt   one line per block: its template IDs (E5 -> 5)
  test_labels.txt       per test event: the label of its block (1 = abnormal)
  test_blocks.csv       one row per test block: BlockId, events in log order, label
  report.json           counts

Usage: python tools/build_hdfs.py [--raw_dir <HDFS_v1 folder>] [--out_dir data/HDFS]
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N_LINES = 11_175_629      # lines of HDFS.log
TRAIN_FRAC = 0.8
UNKNOWN = '99'            # test template that never occurs in training
DELETION = ('21', '23')   # E21 'Deleting block', E23 'NameSystem.delete ... added to invalidSet'

# Loghub's HDFS templates (HDFS_v1 preprocessed/HDFS.log_templates.csv); [*] stands for any text.
# Every line of HDFS.log matches exactly one of them and names exactly one block.
TEMPLATES = {
    1: '[*]Adding an already existing block[*]',
    2: '[*]Verification succeeded for[*]',
    3: '[*]Served block[*]to[*]',
    4: '[*]Got exception while serving[*]to[*]',
    5: '[*]Receiving block[*]src:[*]dest:[*]',
    6: '[*]Received block[*]src:[*]dest:[*]of size[*]',
    7: '[*]writeBlock[*]received exception[*]',
    8: '[*]PacketResponder[*]for block[*]Interrupted[*]',
    9: '[*]Received block[*]of size[*]from[*]',
    10: '[*]PacketResponder[*]Exception[*]',
    11: '[*]PacketResponder[*]for block[*]terminating[*]',
    12: '[*]:Exception writing block[*]to mirror[*]',
    13: '[*]Receiving empty packet for block[*]',
    14: '[*]Exception in receiveBlock for block[*]',
    15: '[*]Changing block file offset of block[*]from[*]to[*]meta file offset to[*]',
    16: '[*]:Transmitted block[*]to[*]',
    17: '[*]:Failed to transfer[*]to[*]got[*]',
    18: '[*]Starting thread to transfer block[*]to[*]',
    19: '[*]Reopen Block[*]',
    20: '[*]Unexpected error trying to delete block[*]BlockInfo not found in volumeMap[*]',
    21: '[*]Deleting block[*]file[*]',
    22: '[*]BLOCK* NameSystem[*]allocateBlock:[*]',
    23: '[*]BLOCK* NameSystem[*]delete:[*]is added to invalidSet of[*]',
    24: '[*]BLOCK* Removing block[*]from neededReplications as it does not belong to any file[*]',
    25: '[*]BLOCK* ask[*]to replicate[*]to[*]',
    26: '[*]BLOCK* NameSystem[*]addStoredBlock: blockMap updated:[*]is added to[*]size[*]',
    27: '[*]BLOCK* NameSystem[*]addStoredBlock: Redundant addStoredBlock request received for[*]on[*]size[*]',
    28: '[*]BLOCK* NameSystem[*]addStoredBlock: addStoredBlock request received for[*]on[*]size[*]'
        'But it does not belong to any file[*]',
    29: '[*]PendingReplicationMonitor timed out block[*]',
}
TEMPLATE_RE = re.compile('|'.join(f'(?P<E{i}>' + '.*'.join(map(re.escape, t.split('[*]'))) + ')'
                                  for i, t in TEMPLATES.items()), re.S)
BLOCK_RE = re.compile(r'blk_-?\d+')

GET_LOGS = """
The Loghub HDFS_v1 files are needed in {raw}:
  HDFS.log  and  anomaly_label.csv
`python run.py data hdfs` downloads them. By hand: download HDFS_v1.zip from
https://drive.google.com/drive/folders/12wRdNl1mCsRojqOptp56MAe6V0XH4UD6
(Loghub's release: https://zenodo.org/records/8196385) and run  unzip HDFS_v1.zip -d {raw}
or pass --raw_dir <HDFS_v1 folder>.
"""


def find(raw_dir: Path, name: str) -> Path:
    for path in (raw_dir / name, raw_dir / 'preprocessed' / name):
        if path.is_file():
            return path
    raw_dir.mkdir(parents=True, exist_ok=True)
    sys.exit(f'missing {name}\n' + GET_LOGS.format(raw=raw_dir))


def read_blocks(log_path: Path) -> dict:
    """Block ID -> its template IDs ('5', '22', ...) in log order; blocks in order of first line."""
    blocks = {}
    with open(log_path, errors='ignore') as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip('\n')
            content = line.split(': ', 1)[1] if ': ' in line else line
            match, ids = TEMPLATE_RE.fullmatch(content), BLOCK_RE.findall(line)
            if match is None or len(set(ids)) != 1:
                sys.exit(f'HDFS.log line {n:,} matches no HDFS template or does not name exactly one block:\n'
                         f'  {line[:200]}')
            blocks.setdefault(ids[0], []).append(match.lastgroup[1:])
    return blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--raw_dir', type=Path, default=ROOT / 'data' / 'HDFS' / 'raw',
                    help='Loghub HDFS_v1 folder (default data/HDFS/raw)')
    ap.add_argument('--out_dir', type=Path, default=ROOT / 'data' / 'HDFS')
    args = ap.parse_args()
    raw_dir = args.raw_dir.expanduser().resolve()
    log_path, labels_path = find(raw_dir, 'HDFS.log'), find(raw_dir, 'anomaly_label.csv')

    import pandas as pd
    print(f'Parsing {log_path} ...', flush=True)
    blocks = read_blocks(log_path)
    block_ids, events = list(blocks), list(blocks.values())
    n_events = sum(map(len, events))
    if n_events != N_LINES:
        sys.exit(f'{n_events:,} lines in HDFS.log, the full HDFS_v1 release has {N_LINES:,}\n'
                 + GET_LOGS.format(raw=raw_dir))
    labels = pd.read_csv(labels_path).set_index('BlockId')['Label']
    label = pd.Series(block_ids).map(labels)
    if label.isna().any():
        sys.exit('a block of HDFS.log has no label in anomaly_label.csv')
    abnormal = label.eq('Anomaly').astype(int).tolist()

    n_period = int(round(TRAIN_FRAC * len(events)))
    train = [e for e, a in zip(events[:n_period], abnormal[:n_period]) if not a]
    test, test_labels = events[n_period:], abnormal[n_period:]
    known = {t for block in train for t in block}
    assert UNKNOWN not in known

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    copies = 0
    with open(out / 'train.txt', 'w') as f:
        for block in train:
            block = sorted(block, key=int)
            f.write(' '.join(block) + '\n')
            if any(t in DELETION for t in block):
                rest = [t for t in block if t not in DELETION]
                if rest:
                    f.write(' '.join(rest) + '\n')
                    copies += 1
    with open(out / 'test.txt', 'w') as f:
        for block in test:
            f.write(' '.join(sorted((t if t in known else UNKNOWN for t in block), key=int)) + '\n')
    with open(out / 'test_labels.txt', 'w') as f:
        for block, a in zip(test, test_labels):
            f.write(' '.join([str(a)] * len(block)) + '\n')
    pd.DataFrame({'index': range(len(test)), 'BlockId': block_ids[n_period:],
                  'events': [' '.join('E' + t for t in block) for block in test],
                  'n_events': [len(block) for block in test], 'label': test_labels}
                 ).to_csv(out / 'test_blocks.csv', index=False)

    report = dict(raw_dir=str(raw_dir), train_frac=TRAIN_FRAC, train_period_blocks=n_period,
                  train_blocks=len(train), left_out_abnormal_blocks=n_period - len(train),
                  deletion_copies=copies, train_lines=len(train) + copies,
                  training_templates=len(known), test_blocks=len(test),
                  abnormal_test_blocks=int(sum(test_labels)),
                  test_events_with_unknown_template=sum(t not in known for block in test for t in block),
                  longest_block=max(map(len, events)))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print(f'HDFS data written to {out}')


if __name__ == '__main__':
    main()
