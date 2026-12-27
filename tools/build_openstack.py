"""Build the OpenStack detection data (data/OpenStack) from the Loghub raw logs.

Input (--raw_dir, default data/OpenStack/raw): the Loghub OpenStack files
  openstack_normal1.log   openstack_normal2.log   openstack_abnormal.log   anomaly_labels.txt
They are in Loghub's OpenStack.tar.gz (https://zenodo.org/records/8196385), which
`python run.py data os` downloads and unpacks there (tools/download_data.py).

Steps
  1. One Drain pass over the three logs together (Loghub's OpenStack settings: log format,
     st 0.5, depth 5, plus UUID / long-hex masks), so all files share one template set.
     Wildcards that only ever hold a few plain words ("VM Started / Paused / Stopped") are put
     back into the template. Event IDs 1..K by first appearance (normal1, normal2, abnormal).
  2. Blocks are clock-aligned 180-second windows of all parsed lines, in file order.
     train.txt: the windows of openstack_normal1.log.
     test.txt:  the windows of openstack_abnormal.log, then those of openstack_normal2.log
                (the two test logs in time order; they do not overlap in time).
  3. Labels from anomaly_labels.txt: a line is anomalous if it names one of the four listed
     VM instances; a window is abnormal if it holds an anomalous line.
  4. Per event, the duration its line reports ("Took <x> seconds ..."), else 0.

Output (--out_dir, default data/OpenStack)
  train.txt, test.txt          one line per block: its event IDs in log order
  test_labels.txt              per test event: the label of its block (1 = abnormal)
  train_params.txt, test_params.txt   per event: the reported duration in seconds, else 0
  windows.csv                  one row per test block (source log, time span, events, label)
  templates.csv                event ID -> Drain template
  report.json                  counts

Needs Loghub's logparser (Python 3.7; see README, "Installation"):
  conda run -n logparser python tools/build_openstack.py
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import OrderedDict
from itertools import groupby

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LOG_FORMAT = r"<Logrecord> <Date> <Time> <Pid> <Level> <Component> \[<ADDR>\] <Content>"
# Loghub's OpenStack masks (IPs, paths, numbers), preceded by masks for UUIDs and long hex IDs, so
# that one template does not split into one template per VM instance.
REGEX = [r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
         r"\b[0-9a-fA-F]{16,}\b",
         r"((\d+\.){3}\d+,?)+", r"/.+?\s", r"\d+"]
ST, DEPTH = 0.5, 5
# A wildcard whose (masked) values are always plain words, at most REFINE_MAX_VALUES of them, goes
# back into the template; numbers, IDs, IPs and paths stay masked.
REFINE_WORD = re.compile(r"[(\[]?[A-Za-z][A-Za-z_\-]*[)\]]?[.,:;]?")
REFINE_MAX_VALUES = 10
WINDOW_SECONDS = 180
SPLITS = OrderedDict([("train", "openstack_normal1.log"),
                      ("test_normal", "openstack_normal2.log"),
                      ("test_abnormal", "openstack_abnormal.log")])
TEST_ORDER = ("test_abnormal", "test_normal")
# Loghub's full release; a shorter file is a sample or a truncated copy.
RAW_LINES = {"openstack_normal1.log": 52312, "openstack_normal2.log": 137074,
             "openstack_abnormal.log": 18434}
N_ANOMALOUS_LINES = 112   # 4 VMs x 28 lines in openstack_abnormal.log
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
DURATION = r"Took (\d+(?:\.\d+)?) seconds"

GET_LOGS = """
The Loghub OpenStack logs are needed in {raw}:
  openstack_normal1.log  openstack_normal2.log  openstack_abnormal.log  anomaly_labels.txt
`python run.py data os` downloads them. By hand: download OpenStack.tar.gz from
https://drive.google.com/drive/folders/12wRdNl1mCsRojqOptp56MAe6V0XH4UD6
(Loghub's release: https://zenodo.org/records/8196385) and run  tar -xzf OpenStack.tar.gz -C {raw}
or pass --raw_dir <folder with the files>.
"""


def check_raw(raw_dir):
    problems = []
    for name in list(SPLITS.values()) + ["anomaly_labels.txt"]:
        path = os.path.join(raw_dir, name)
        if not os.path.isfile(path):
            problems.append("missing " + name)
        elif name in RAW_LINES:
            with open(path, "rb") as f:
                n = sum(1 for _ in f)
            if n != RAW_LINES[name]:
                problems.append("%s has %d lines, the full Loghub file has %d" % (name, n, RAW_LINES[name]))
    if problems:
        os.makedirs(raw_dir, exist_ok=True)
        sys.exit("\n".join(problems) + "\n" + GET_LOGS.format(raw=raw_dir))


def masked_tokens(content):
    for rex in REGEX:
        content = re.sub(rex, "<*>", content)
    return content.strip().split()


def refine_templates(df):
    """Put back wildcards that only ever hold a few plain words (see REFINE_WORD)."""
    tokens = df["Content"].astype(str).map(masked_tokens)
    templates = df["EventTemplate"].map(str.split)
    values = {}
    for tpl, tok in zip(templates, tokens):
        if len(tpl) != len(tok):
            raise ValueError("template and masked content differ in length: %r" % " ".join(tpl))
        for i, (a, b) in enumerate(zip(tpl, tok)):
            if a == "<*>":
                values.setdefault(" ".join(tpl), {}).setdefault(i, set()).add(b)
    literal = {key: [i for i, vals in pos.items()
                     if len(vals) <= REFINE_MAX_VALUES and all(REFINE_WORD.fullmatch(v) for v in vals)]
               for key, pos in values.items()}
    refined = []
    for tpl, tok in zip(templates, tokens):
        out = list(tpl)
        for i in literal.get(" ".join(tpl), []):
            out[i] = tok[i]
        refined.append(" ".join(out))
    df["EventTemplate"] = refined
    df["EventId"] = [hashlib.md5(t.encode("utf-8")).hexdigest()[0:8] for t in refined]


def parse(raw_dir):
    """One Drain pass over the three logs; each kept line tagged with its split and event ID."""
    from logparser.Drain import LogParser

    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "combined.log"), "w") as out:
            for raw in SPLITS.values():
                with open(os.path.join(raw_dir, raw), errors="ignore") as f:
                    out.write("\n".join(f.read().splitlines()) + "\n")
        parser = LogParser(LOG_FORMAT, indir=tmp, outdir=tmp, depth=DEPTH, st=ST, rex=REGEX)
        parser.parse("combined.log")
        df = parser.df_log
    refine_templates(df)
    # Drain skips lines that do not match the log format (traceback continuations); re-match
    # the same format regex to attribute each kept line to its file.
    _, regex = parser.generate_logformat_regex(LOG_FORMAT)
    source = []
    for name, raw in SPLITS.items():
        with open(os.path.join(raw_dir, raw), errors="ignore") as f:
            source += [name] * sum(1 for line in f if regex.search(line.strip()))
    assert len(source) == len(df), (len(source), len(df))
    df["Split"] = source
    ids = OrderedDict()
    for eid in df["EventId"]:
        ids.setdefault(eid, len(ids) + 1)
    df["Key"] = df["EventId"].map(ids)
    return df


def windows_of(part):
    """Consecutive runs of the same clock-aligned window, in file order."""
    rows = zip((part["Seconds"] // WINDOW_SECONDS).tolist(), part["Key"].tolist(),
               part["Anomalous"].tolist(), part["Timestamp"].tolist(), part["Param"].tolist())
    out = []
    for k, grp in groupby(rows, key=lambda r: r[0]):
        grp = list(grp)
        out.append(dict(window=k, keys=[r[1] for r in grp], line_labels=[r[2] for r in grp],
                        first=grp[0][3], last=grp[-1][3], params=[r[4] for r in grp]))
    return out


def write_lines(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(" ".join(map(str, r)) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_dir", default=os.path.join(ROOT, "data", "OpenStack", "raw"),
                    help="folder with the Loghub OpenStack files (default data/OpenStack/raw)")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "data", "OpenStack"))
    args = ap.parse_args()
    raw_dir, out_dir = os.path.abspath(os.path.expanduser(args.raw_dir)), os.path.abspath(args.out_dir)
    check_raw(raw_dir)
    try:
        import logparser.Drain  # noqa: F401
        import pandas as pd
    except ImportError:
        sys.exit("Loghub's logparser is not installed in this Python. Run the builder in the logparser "
                 "environment (README, \"Installation\"): conda run -n logparser python tools/build_openstack.py")

    df = parse(raw_dir)
    with open(os.path.join(raw_dir, "anomaly_labels.txt")) as f:
        bad = [l.strip() for l in f if re.fullmatch(UUID, l.strip())]
    assert len(bad) == 4, bad
    text = df["ADDR"].astype(str) + " " + df["Content"].astype(str)
    df["Anomalous"] = text.apply(lambda s: int(any(v in s for v in bad)))
    per_split = df.groupby("Split")["Anomalous"].sum().to_dict()
    assert per_split.get("train", 0) == 0 and per_split.get("test_normal", 0) == 0, per_split
    assert per_split.get("test_abnormal") == N_ANOMALOUS_LINES, per_split
    df["Timestamp"] = df["Date"] + " " + df["Time"]
    df["Seconds"] = pd.to_datetime(df["Timestamp"]).values.astype("datetime64[s]").astype("int64")
    df["Param"] = df["Content"].astype(str).str.extract(DURATION, expand=False).astype(float).fillna(0.0)

    os.makedirs(out_dir, exist_ok=True)
    templates = (df.groupby(["Key", "EventId", "EventTemplate"]).size()
                 .reset_index(name="Occurrences").sort_values("Key"))
    templates.to_csv(os.path.join(out_dir, "templates.csv"), index=False)

    parts = {name: df[df["Split"] == name] for name in SPLITS}
    train = windows_of(parts["train"])
    test = [(name, win) for name in TEST_ORDER for win in windows_of(parts[name])]
    labels = [int(any(win["line_labels"])) for _, win in test]
    write_lines(os.path.join(out_dir, "train.txt"), [win["keys"] for win in train])
    write_lines(os.path.join(out_dir, "test.txt"), [win["keys"] for _, win in test])
    write_lines(os.path.join(out_dir, "test_labels.txt"),
                [[lab] * len(win["keys"]) for lab, (_, win) in zip(labels, test)])
    write_lines(os.path.join(out_dir, "train_params.txt"), [win["params"] for win in train])
    write_lines(os.path.join(out_dir, "test_params.txt"), [win["params"] for _, win in test])
    with open(os.path.join(out_dir, "windows.csv"), "w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["index", "source_log", "window_start", "first_line", "last_line",
                     "events", "anomalous_lines", "label"])
        for i, ((name, win), lab) in enumerate(zip(test, labels)):
            wr.writerow([i, SPLITS[name], str(pd.Timestamp(win["window"] * WINDOW_SECONDS, unit="s")),
                         win["first"], win["last"], len(win["keys"]), sum(win["line_labels"]), lab])

    report = OrderedDict(
        raw_dir=raw_dir, drain=OrderedDict(log_format=LOG_FORMAT, regex=REGEX, st=ST, depth=DEPTH),
        templates=int(df["Key"].max()), window_seconds=WINDOW_SECONDS,
        train_blocks=len(train), test_blocks=len(test), abnormal_test_blocks=int(sum(labels)),
        longest_block=max(len(win["keys"]) for win in train + [x for _, x in test]),
        train_events=sum(len(win["keys"]) for win in train),
        test_events=sum(len(win["keys"]) for _, win in test),
        anomalous_lines=N_ANOMALOUS_LINES, anomalous_vms=bad)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print("OpenStack data written to %s" % out_dir)


if __name__ == "__main__":
    main()
