"""Download, extract and subsample extra CAMI III samples, one at a time.
Usage (from the project root):
    python src\\data\\batch_download_extract.py 2 3 4 5
Resumable: samples that already have labels are skipped, partial downloads resume (curl -C -).
Raw files of each finished sample are deleted to save disk (samples 0 and 1 are never touched).
"""
import shutil, subprocess, sys
from pathlib import Path

ROOT = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
RAW = ROOT / "data/raw"
URL = "https://s3.bi.denbi.de/swift/v1/cami/cami3_toydata/human-gut-toy/sample_{n}_reads.tar.gz"
PER_GENUS = 1500          # fragments per genus per sample
MIN_FREE_GB = 20

samples = [int(a) for a in sys.argv[1:]]
if not samples or any(n in (0, 1) for n in samples):
    sys.exit("give sample numbers other than 0 and 1, e.g. 2 3 4 5")

failed = []
for n in samples:
    done = ROOT / f"data/processed/other_samples/sample_{n}/labels_aligned/test_labels.tsv"
    if done.exists():
        print(f"sample {n}: already done, skipping"); continue
    free = shutil.disk_usage(RAW).free / 1e9
    if free < MIN_FREE_GB:
        print(f"STOP: only {free:.0f} GB free (need {MIN_FREE_GB})"); break
    tar, folder = RAW / f"sample_{n}_reads.tar.gz", RAW / f"sample_{n}_reads"
    try:
        print(f"\n=== sample {n}: download ===", flush=True)
        subprocess.run(["curl.exe", "-L", "-C", "-", "--fail", "-o", str(tar), URL.format(n=n)], check=True)
        print(f"=== sample {n}: extract archive ===", flush=True)
        subprocess.run(["tar", "-xzf", str(tar), "-C", str(RAW)], check=True)
        print(f"=== sample {n}: subsample genera ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / "src/data/extract_other_sample.py"), str(n), str(PER_GENUS)], check=True)
        if not done.exists():
            raise RuntimeError("labels file missing after extraction")
        shutil.rmtree(folder, ignore_errors=True); tar.unlink(missing_ok=True)
        print(f"sample {n}: finished, raw files removed", flush=True)
    except Exception as e:
        print(f"sample {n}: FAILED -> {e}", flush=True); failed.append(n)

print("\nfinished. failed samples:", failed or "none")
