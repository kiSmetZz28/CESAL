# CESAL

**Cloud–Edge Security Analytics for Log-Based Incident Detection, Classification, and Controlled Response**

CESAL detects incidents in system logs on the edge, verifies uncertain cases in the cloud, and maps detected incidents to predefined response workflows. It is evaluated on the Loghub benchmarks **HDFS** and **OpenStack**.

<p align="center">
  <img src="pictures/framework.png" width="800">
</p>

- **Edge detection.** Q-BAT scores every log block. It is an ensemble of three EM-AT models, quantized to 8-bit activations and 4-bit weights and exported to ExecuTorch. A block is detected when 2 of the 3 flag it.
- **Routing.** The 10% of blocks whose edge scores lie closest to the thresholds (Mahalanobis distance) go to the cloud.
- **Cloud verification.** BAT re-checks the routed blocks by majority vote. It is the full-precision ensemble of 81 EM-AT models: depth 3/6/8 × batch 32/64/96 × epochs 3/6/10 × k 3/4/5. Each learner has its own EM-GMM threshold, fitted without labels.
- **Classification and response (HDFS).** Detected blocks are queued and classified by retrieval rules and an LLM. Each is then mapped to a predefined response workflow, or to human investigation for unknown types. Workflows are selected, not executed.

Here, the edge and cloud sides run on one machine, but in separate Conda environments and processes. The edge side runs only the quantized `.pte` programs, on CPU.

## Requirements

- x86-64 Linux (WSL2 on Windows). You need Conda, or Docker with the NVIDIA Container Toolkit.
- An NVIDIA GPU with CUDA 12.4.
- RAM: OpenStack runs within 32 GB. HDFS training and evaluation need more than 32 GB; Step 4 shows how to run them on a separate GPU node or skip them with the prepared models.
- A Hugging Face token, only for the license-gated Llama-3.1-8B-Instruct and Gemma-2-9B-IT backbones.

## Step-by-step guide

Run every command from the repository root.

### Step 1. Install

**Option A, Conda (recommended):**

```bash
./install.sh
```

This script:
1. creates the three Conda environments below;
2. installs their pinned requirements and CESAL;
3. installs the ExecuTorch 0.5.0 runtime;
4. runs the software checks (Step 3).

Rerunning it reuses existing environments.

To install by hand instead:

```bash
conda create -yn cesal-edge python=3.10.0
conda run -n cesal-edge pip install -r environment/edge/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
conda run -n cesal-edge pip install -e .
conda run -n cesal-edge python tools/setup_executorch.py      # ExecuTorch 0.5.0 + torchao

conda create -yn cesal-cloud python=3.10.0
conda run -n cesal-cloud pip install -r environment/cloud/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
conda run -n cesal-cloud pip install -e .

conda create -yn logparser python=3.7
conda run -n logparser pip install -r environment/logparser/requirements.txt
```

| Environment   | What runs in it                                                                                     |
| ------------- | --------------------------------------------------------------------------------------------------- |
| `cesal-edge`  | `run.py` itself, Q-BAT export, edge detection through ExecuTorch on CPU, routing                    |
| `cesal-cloud` | BAT training, EM-GMM thresholds, cloud verification, all-trio scoring, LLM classification, response |
| `logparser`   | The Drain parser for the OpenStack logs (`run.py data os`)                                          |

You only activate `cesal-edge`. `run.py` starts the GPU stages in `cesal-cloud` and the parser in `logparser` by itself. If those environments are not under your Conda installation, set `$CESAL_CLOUD_PYTHON` and `$CESAL_LOGPARSER_PYTHON` to their interpreters.

**Option B, Docker:**

```bash
docker pull ghcr.io/kismetzz28/cesal:v1.3
docker run -it --gpus all \
    -v "$PWD/data:/app/data" -v "$PWD/checkpoints:/app/checkpoints" -v "$PWD/outputs:/app/outputs" \
    -v cesal-hf:/root/.cache/huggingface ghcr.io/kismetzz28/cesal:v1.3
```

The image holds the three environments and the ExecuTorch runtime; `docker build -t ghcr.io/kismetzz28/cesal:v1.3 .` builds it from this repository instead. Run it from the repository root, so that the mounted `data/` folder holds `data/HDFS/open_set/`. The shell opens in `/app` with `cesal-edge` active; continue with Step 2 inside it.

### Step 2. Download and build the data

```bash
conda activate cesal-edge
python run.py data hdfs
python run.py data os
```

For each dataset, `run.py data`:
1. downloads Loghub's archive (`OpenStack.tar.gz` or `HDFS_v1.zip`) from the [CESAL data folder](https://drive.google.com/drive/folders/12wRdNl1mCsRojqOptp56MAe6V0XH4UD6) on Google Drive, unless the raw files are already in place;
2. checks it against the MD5 checksum of Loghub's release on Zenodo ([record 8196385](https://zenodo.org/records/8196385));
3. unpacks it into `data/<dataset>/raw/`;
4. builds the model inputs in `data/<dataset>/`.

Both datasets are public benchmarks of machine-generated system logs, with no personal data. To download by hand, get the two archives from the folder or from Zenodo, then unpack them:

```bash
mkdir -p data/OpenStack/raw && tar -xzf OpenStack.tar.gz -C data/OpenStack/raw
mkdir -p data/HDFS/raw && unzip HDFS_v1.zip -d data/HDFS/raw
```

| Dataset   | The builder reads (in `data/<dataset>/raw/`)                                                      | It writes                                                                              |
| --------- | ------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| OpenStack | `openstack_normal1.log`, `openstack_normal2.log`, `openstack_abnormal.log`, `anomaly_labels.txt` | `data/OpenStack/`: `train.txt`, `test.txt`, `test_labels.txt`, windows and templates   |
| HDFS      | `HDFS.log`, `preprocessed/anomaly_label.csv`                                                      | `data/HDFS/`: `train.txt`, `test.txt`, `test_labels.txt`, `test_blocks.csv`            |

- **What the builders do.** OpenStack ([tools/build_openstack.py](tools/build_openstack.py)) parses the logs with Drain and cuts them into 180-second windows. HDFS ([tools/build_hdfs.py](tools/build_hdfs.py)) matches each line to one of Loghub's 29 HDFS templates and makes one block per block ID, in time order: the normal blocks of the first 80% are the training set, and the last 20% are the test set.
- **Other folders.** If the logs are elsewhere, add `--raw_dir DIR`; nothing is downloaded then. If a file is missing, the builder names it.
- **Classification data.** `data/HDFS/open_set/` holds the classification test set and knowledge base, and comes with the repository. `python -m incident_response.data_prep` rebuilds it from `preprocessed/Event_traces.csv` of `HDFS_v1.zip`.

### Step 3. Check the installation

```bash
python run.py check
```

Each component is reported as `VERIFIED`, and the run ends with `Core software checks completed successfully.` Diagnostics go to `outputs/checks/`. `install.sh` already ran this check; run it again after changing an environment.

### Step 4. Train and evaluate BAT (HDFS)

Steps 4–7 run the CESAL pipeline on HDFS, one stage at a time, for master seed 44. `python run.py all hdfs` runs Steps 4–7 in one command. It skips stages whose results already exist, so an interrupted run continues where it stopped; `--redo` runs them again.

```bash
python run.py train hdfs
python run.py eval hdfs
```

1. `train`: trains the 81 BAT learners on the GPU → `checkpoints/bat/hdfs/s44/`.
2. `eval`: fits each learner's EM-GMM threshold, scores the BAT majority vote and derives the deployed Q-BAT trio's edge thresholds → `outputs/hdfs/s44/`.

Both need more than 32 GB RAM. On a smaller workstation, run them on a large-memory GPU node: install CESAL and build the HDFS data there (Steps 1–2), run the two commands in `cesal-cloud`, then copy `checkpoints/bat/hdfs/s44/` and `outputs/hdfs/s44/` back.

**Prepared models.** To skip this step, run `python run.py download hdfs`. It downloads the 81 BAT learners with their EM-GMM thresholds (3.8 GB) and the deployed trio's ExecuTorch programs with their edge thresholds (89 MB) from the [CESAL models folder](https://drive.google.com/drive/folders/1a9muVKutsiJWzy-xdrSXqYdiiO0OUG3C). It checks each zip's MD5 and unpacks it into `checkpoints/` and `outputs/hdfs/s44/`; `convert` then finds the trio in place. `download hdfs bat` or `download hdfs qbat` fetches one kind only. The BAT column of the summary (Step 6) stays empty until `eval hdfs` runs on a large-memory node.

### Step 5. Run edge and cloud detection (HDFS)

```bash
python run.py convert hdfs
python run.py infer hdfs
```

1. `convert`: quantizes the deployed Q-BAT trio and exports it to ExecuTorch → `checkpoints/qbat/hdfs/s44/*.pte`.
2. `infer`: the trio scores every test block on the CPU, the 10% of blocks closest to the thresholds are routed to BAT for verification on the GPU, and the two are merged → `outputs/hdfs/s44/detect/`.

### Step 6. Read the results

```bash
python run.py summary hdfs
```

The summary prints BAT, Q-BAT and CESAL for each seed as F1 (false positives/false negatives), and their mean over the seeds. Every score is block-level: each test block gets one decision (its highest event score against the threshold) and is counted once; a detection never spreads to other blocks. It is written to `outputs/<dataset>/summary.txt`.

Precision and recall are in `bat_evaluation.json` for BAT and in `trios/trios.json` for the OpenStack Q-BAT and CESAL rows; `run.py infer` prints them for the deployed trio. Each seed's files:

```
checkpoints/bat/<dataset>/s<seed>/     81 BAT checkpoints (train also writes training_manifest.json)
checkpoints/qbat/<dataset>/s<seed>/    the Q-BAT .pte files (the trio, or all 81 after convert all), each with a .pte.json record
outputs/<dataset>/s<seed>/
    config/                            the resolved training and inference configs
    thresholds_cloud.yaml              the 81 EM-GMM thresholds
    thresholds_edge.yaml               the trio's thresholds (taken from BAT)
    bat_evaluation.json                BAT majority vote: P, R, F1, false positives and negatives
    scores/                            each learner's block scores and EM-GMM score pool
    detect/                            edge scores, routed blocks, cloud and merged predictions
    trios/                             every trio's Q-BAT and CESAL result (OpenStack)
```

### Step 7. Incident classification and response (HDFS)

These run in `cesal-cloud`:

```bash
conda activate cesal-cloud

# Response: queue the blocks detected in Step 5, classify them, select their workflows
python run.py respond

# Table 7: open-set classification of the HDFS anomaly types (no detection run needed)
python run.py classify qwen2.5-14b-instruct     # CESAL's backbone
python run.py classify                          # all four backbones in configs/llm/hdfs.yaml

# The Table 1 workflow of one anomaly type, or of every classified block
python -m incident_response.workflows --label "Replica immediately deleted"
python -m incident_response.workflows --results outputs/hdfs/llm/results_Qwen_Qwen2.5-14B-Instruct.csv
```

- **Results.** `respond` and `classify` write their results to `outputs/hdfs/llm/`. The Qwen2.5-14B-Instruct weights are downloaded from Hugging Face on first use.
- **Queues.** `respond` puts each detected block in the edge queue `Q_E`, or in the cloud queue `Q_C` if it was routed. Blocks of an unknown type get the Unknown Anomaly Types workflow.
- **Workflows are not executed.** Their steps act on a live Hadoop cluster, and the repository includes no cluster or credentials. The commands print each workflow and mark the approval-gated steps.
- **Gated backbones.** For Llama-3.1-8B-Instruct and Gemma-2-9B-IT, accept their licenses on Hugging Face and run `hf auth login`.
- **16 GB GPUs.** Run `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` first; the Docker image sets it.

<p align="center">
  <img src="pictures/llm_module.png" width="850">
</p>

### Step 8. Run the OpenStack experiments

```bash
python run.py all os
```

OpenStack reports the mean over five master seeds (59, 82, 11, 67, 80) and, for Q-BAT and CESAL, over every trio of each seed's learners. For each seed, `all os` runs `train`, `eval`, `convert` and `infer` as in Steps 4–5, then `trios`, which computes Q-BAT and CESAL for every trio of the 81 learners → `outputs/os/s<seed>/trios/`. It ends with the five-seed summary (`python run.py summary os`), which also shows the deployed trio's end-to-end result. OpenStack runs within 32 GB RAM; classification and response are HDFS-only.

**Prepared models.** To skip training, run `python run.py download os` first. For each seed, it downloads the BAT zip (the 81 learners and their EM-GMM thresholds, 3.75 GB) and the Q-BAT zip (all 81 learners as ExecuTorch programs and the trio's edge thresholds, 2.0 GB), checks their MD5 and unpacks them. `all os` then skips `train` and `convert`. `python run.py convert os all` exports all 81 learners from your own checkpoints.

**Optional quick check.** Run seed 59 alone first: `python run.py all os --seed 59`. Then run `python run.py smoke`, a small edge-to-cloud check on its models.

## Running one stage at a time

`python run.py help` lists every command. `--seed 59` or `--seed 59,82` limits a command to those master seeds.

| Command                               | Environment | What it does                                                                         |
| ------------------------------------- | ----------- | ------------------------------------------------------------------------------------ |
| `python run.py data [os\|hdfs]`       | edge        | Build `data/<dataset>` from the raw logs                                             |
| `python run.py download [os\|hdfs]`   | edge        | Download the prepared BAT and Q-BAT models (`download <dataset> bat\|qbat`: one kind) |
| `python run.py train [os\|hdfs]`      | cloud       | Train the 81 BAT learners (refuses to overwrite checkpoints)                         |
| `python run.py eval [os\|hdfs]`       | cloud       | EM-GMM thresholds, BAT majority vote, Q-BAT thresholds                               |
| `python run.py convert [os\|hdfs]`    | edge        | Quantize and export the deployed trio (`convert <dataset> all`: all 81 learners)     |
| `python run.py infer [os\|hdfs] [R]`  | edge        | Edge scan → route a share R of the blocks (default 0.1) → cloud verification → merge |
| `python run.py trios [os\|hdfs]`      | cloud       | Q-BAT and CESAL over every trio of the 81 learners                                   |
| `python run.py summary [os\|hdfs]`    | any         | BAT, Q-BAT and CESAL per seed and their mean                                         |
| `python run.py sweep [os\|hdfs] [Rs]` | edge        | Routing-ratio sweep, e.g. `sweep hdfs 0.05,0.1,0.2,0.3`                              |
| `python run.py smoke`                 | edge        | Small edge-to-cloud check on the seed-59 OpenStack models                            |
| `python run.py check`                 | edge        | Software checks                                                                      |

Run each command from `cesal-edge`. Commands marked cloud are started in `cesal-cloud` automatically when `all` runs them; to run one on its own, activate `cesal-cloud` first.

- **Configs.** The files in `configs/training/` and `configs/inference/` are templates, in which `{seed}` stands for the master seed.
- **Edge runtime.** The edge stage runs the `.pte` programs with the ExecuTorch Python bindings, or else with the C++ `executor_runner`. Each learner's inputs are scored in parallel chunks; `edge_workers` in the inference config sets their number.
- **Trio scoring.** `trios` scores all 81 learners on the GPU, in full precision and with the A8W4 arithmetic of the exported programs.

## Repository structure

<pre>
CESAL/
├── run.py                         # CLI (python run.py help)
├── install.sh, Dockerfile         # The three environments + ExecuTorch
├── cesal_core/
│   ├── data/                      # Block inputs, context features, bootstrap samples
│   ├── models/                    # EM-AT and EM-GMM thresholding, EMAT.fit_threshold (Sec. 3.5.1)
│   └── utils/                     # Energy scores, voting, seeds, config templates, metrics
├── training_pipeline/             # BAT training and evaluation (Sec. 3.5.2, Algorithm 1)
├── quantization/qbat_export.py    # Q-BAT quantization and ExecuTorch export (Sec. 3.5.3)
├── cesal_inference_pipeline/
│   ├── lad_qbat_edge.py           # Edge detection with Q-BAT (Sec. 3.6, Algorithm 2)
│   ├── routing.py                 # Mahalanobis distance-based routing (Sec. 3.6.1, Algorithm 3)
│   ├── lad_bat_cloud.py           # Cloud verification with BAT (Sec. 3.6, Algorithm 2)
│   ├── run.py, cloud_runner.py    # Edge → routing → cloud driver (Sec. 3.6)
│   ├── all_trios.py               # Q-BAT and CESAL over every trio
│   ├── sweep.py                   # Routing-ratio sweep
│   └── executorch/                # ExecuTorch 0.5.0 runtime (tools/setup_executorch.py)
├── incident_response/
│   ├── queues.py                  # Edge and cloud anomaly queues Q_E / Q_C (Sec. 3.1)
│   ├── classifier.py              # RAG retrieval and LLM open-set classification (Sec. 3.7)
│   ├── workflows.py               # Response workflows and escalation policy (Table 1)
│   ├── process_queues.py          # Queues → classification → workflow (Sec. 3.7)
│   └── evaluate.py, data_prep.py  # Open-set evaluation (Sec. 4.6, Table 7)
├── configs/                       # training/, inference/ ({os,hdfs}.yaml), llm/hdfs.yaml
├── data/                          # Built in Step 2; HDFS/open_set/ comes with the repository
├── environment/                   # Pinned requirements: edge/, cloud/, logparser/
├── tests/                         # Unit tests (python -m pytest tests)
└── tools/                         # download_data.py, download_models.py, data builders (build_openstack.py, build_hdfs.py)
                                   # (Sec. 3.4), calibrate_edge.py, check_install.py, smoke.py, setup_executorch.py
</pre>
