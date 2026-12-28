#!/usr/bin/env python3
"""Run a Kaggle kernel from kaggle/<name>/: push, wait, download, show the log tail.

Stdlib only, so it needs no project environment (the CLI comes from ``uvx kaggle``).

    python3 scripts/kaggle_run.py run kaggle/smoke
    python3 scripts/kaggle_run.py judge --audio-dir DIR --manifest DIR/manifest.jsonl
    python3 scripts/kaggle_run.py quota

A code file may hold ``__RUN_ID__`` and lines ``# __INCLUDE__ <repo file> as <NAME>``
(replaced by ``NAME = '<file text>'``). ``__USER__`` in the metadata is the token's user.
The token is read from .env into the CLI's environment only and is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "kaggle"
CLI = ["uvx", "kaggle@2.2.6"]
DONE = ("COMPLETE", "ERROR", "CANCEL")


def token() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("KAGGLE_API_TOKEN="):
            value = line.split("=", 1)[1].strip().strip("\"'")
            if value:
                return value
    sys.exit("KAGGLE_API_TOKEN is empty in .env")


def kg(*args: str, check: bool = True, timeout: int = 900) -> str:
    tok = token()
    p = subprocess.run(
        [*CLI, *args], env={**os.environ, "KAGGLE_API_TOKEN": tok},
        capture_output=True, text=True, timeout=timeout,
    )
    out = (p.stdout + p.stderr).replace(tok, "<token>")
    if check and p.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed ({p.returncode}): {out[-1500:]}")
    return out


def username() -> str:
    m = re.search(r"username:\s*(\S+)", kg("config", "view"))
    if not m:
        sys.exit("cannot read the Kaggle username from the token")
    return m.group(1)


def stage(kernel_dir: Path, dest: Path, user: str, run_id: str, datasets: list[str]) -> str:
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text())
    meta["id"] = meta["id"].replace("__USER__", user)
    if datasets:
        meta["dataset_sources"] = datasets
    code = (kernel_dir / meta["code_file"]).read_text(encoding="utf-8")

    def include(m: re.Match[str]) -> str:
        return f"{m.group(2)} = {(ROOT / m.group(1)).read_text(encoding='utf-8')!r}"

    code = re.sub(r"^# __INCLUDE__ (\S+) as (\w+)$", include, code, flags=re.M)
    code = code.replace("__RUN_ID__", run_id)
    (dest / meta["code_file"]).write_text(code, encoding="utf-8")
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return meta["id"]


def run_kernel(kernel_dir: Path, timeout_s: int, datasets: list[str] | None = None,
               run_id: str | None = None, tail: int = 60) -> Path:
    user = username()
    run_id = run_id or uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory() as tmp:
        ref = stage(kernel_dir, Path(tmp), user, run_id, datasets or [])
        for _ in range(60):  # the account allows two GPU sessions at once; wait for a slot
            out = kg("kernels", "push", "-p", tmp, "--accelerator", "NvidiaTeslaT4", "-t", str(timeout_s),
                     check=False)
            if "session count" not in out:
                break
            print("both GPU slots are busy; retrying in 60 s", flush=True)
            time.sleep(60)
    print(out.strip(), flush=True)
    if "successfully pushed" not in out:
        sys.exit("push was refused")
    slug = ref.split("/")[1]
    start = time.time()
    time.sleep(20)
    last = ""
    status = ""
    while time.time() - start < timeout_s + 1800:  # queueing does not count against -t
        raw = kg("kernels", "status", ref, check=False)
        m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', raw)
        status = m.group(1).upper() if m else raw.strip()[-200:]
        if status != last:
            print(f"[{time.time() - start:6.0f}s] {status}", flush=True)
            last = status
        if status.startswith(DONE):
            break
        time.sleep(30)
    else:
        print("gave up waiting; the kernel may still be running")
    dest = OUT / slug
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    print(kg("kernels", "output", ref, "-p", str(dest), check=False).strip()[-600:])
    log = kg("kernels", "logs", ref, check=False)
    (dest / "run.log.txt").write_text(log, encoding="utf-8")
    text, seconds = read_log(log)
    print("--- log tail ---")
    print("\n".join(text.rstrip().splitlines()[-tail:]))
    print(f"--- {status}; last log line at {seconds:.0f}s of kernel time; files in {dest}")
    print(kg("quota", check=False).strip())
    if not status.startswith("COMPLETE"):
        sys.exit(1)
    return dest


def read_log(log: str) -> tuple[str, float]:
    """The CLI prints either plain text or the JSON list of {stream_name,time,data}."""
    try:
        rows = json.loads(log[log.index("["):].strip())
        return "".join(r["data"] for r in rows), max(r["time"] for r in rows)
    except (ValueError, KeyError, TypeError):
        times = [float(x) for x in re.findall(r'"time":\s*([\d.]+)', log)]
        return log, max(times, default=0.0)


# ---------------------------------------------------------------- judge

def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in text)
    kept = "".join(c if unicodedata.category(c)[0] in "LMN" else " "
                   for c in text if c not in "'’\u200c\u200d")
    return kept.split()


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def upload_dataset(folder: Path, user: str, slug: str) -> str:
    ref = f"{user}/{slug}"
    (folder / "dataset-metadata.json").write_text(
        json.dumps({"title": slug, "id": ref, "licenses": [{"name": "other"}]}))
    exists = "ready" in kg("datasets", "status", ref, check=False).lower()
    if exists:
        out = kg("datasets", "version", "-p", str(folder), "-m", "new batch", "--dir-mode", "zip", "-d")
    else:  # datasets are private unless -u is given
        out = kg("datasets", "create", "-p", str(folder), "--dir-mode", "zip")
    print(out.strip()[-500:])
    if "error" in out.lower():
        sys.exit("dataset upload failed")
    time.sleep(15)
    for _ in range(60):
        status = kg("datasets", "status", ref, check=False).strip()
        if status.lower().endswith("ready"):
            return ref
        time.sleep(10)
    sys.exit(f"dataset never became ready: {status}")


def judge(audio_dir: Path, manifest: Path, out_file: Path | None, slug: str, timeout_s: int,
          engines: list[str]) -> None:
    rows = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        sys.exit("manifest is empty or has duplicate ids")
    run_id = uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "audio").mkdir()
        with (folder / "manifest.jsonl").open("w", encoding="utf-8") as fh:
            for i, r in enumerate(rows):
                src = Path(r["path"])
                src = src if src.is_absolute() else audio_dir / src
                name = f"audio/{i:05d}{src.suffix.lower()}"
                shutil.copyfile(src, folder / name)
                # Only these three fields leave the laptop; references stay here.
                fh.write(json.dumps({"id": r["id"], "path": name, "language": r["language"]}) + "\n")
        (folder / "run_id.txt").write_text(run_id)
        (folder / "engines.json").write_text(json.dumps(engines))
        ref = upload_dataset(folder, username(), slug)
    dest = run_kernel(ROOT / "kaggle" / "judge", timeout_s, [ref], run_id, tail=25)
    got = [json.loads(x) for x in (dest / "transcripts.jsonl").read_text(encoding="utf-8").splitlines()]
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dest / "transcripts.jsonl", out_file)
    print(f"{len(got)} transcripts in {out_file or dest / 'transcripts.jsonl'}")
    refs = {r["id"]: r["text"] for r in rows if r.get("text")}
    if refs:
        lang = {r["id"]: r["language"] for r in rows}
        score: dict[tuple[str, str], list[int]] = {}
        for t in got:
            if t["id"] in refs:
                a = words(refs[t["id"]])
                e = edit_distance(a, words(t["text"]))
                for key in ((t["model"], lang[t["id"]]), (t["model"], "all")):
                    s = score.setdefault(key, [0, 0, 0])
                    s[0] += e
                    s[1] += len(a)
                    s[2] += 1
        for (model, language), (e, n, clips) in sorted(score.items()):
            print(f"WER {model} {language}: {100 * e / max(n, 1):.1f}% ({e}/{n} words, {clips} clips)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("kernel_dir", type=Path)
    r.add_argument("--timeout", type=int, default=3600)
    j = sub.add_parser("judge")
    j.add_argument("--audio-dir", type=Path, required=True)
    j.add_argument("--manifest", type=Path, required=True)
    j.add_argument("--out", type=Path)
    j.add_argument("--dataset", default="va-judge-audio")
    j.add_argument("--timeout", type=int, default=2400)
    j.add_argument("--engines", default="whisper,indic", help="comma list: whisper, indic")
    sub.add_parser("quota")
    a = ap.parse_args()
    if a.cmd == "run":
        run_kernel(a.kernel_dir.resolve(), a.timeout)
    elif a.cmd == "judge":
        judge(a.audio_dir, a.manifest, a.out, a.dataset, a.timeout, a.engines.split(","))
    else:
        print(kg("quota").strip())


if __name__ == "__main__":
    main()
