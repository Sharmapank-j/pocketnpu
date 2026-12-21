"""Alternating CPU-only Medimind comparisons with the same prompts as Android."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

from android_compare import CASES, SHORT, compare_pair, parse_reference, workloads


def trial(opt, engine, prompt, count):
    if engine == "PocketNPU":
        args = [opt.pocketnpu, "run", "--model", opt.model, "--raw", "--prompt", prompt,
                "--max-tokens", str(count), "--ctx", "256", "--temp", "0",
                "--repeat-penalty", "1", "--kv", "f16", "--json"]
    else:
        batch_mask = getattr(opt, "batch_mask", None)
        batch_threads = int(batch_mask, 16).bit_count() if batch_mask else opt.threads
        args = [opt.llama, "-t", str(opt.threads), "-tb", str(batch_threads),
                "-m", opt.model, "-p", prompt, "-n", str(count), "-c", "256", "-ngl", "0",
                "--device", "none", "--no-op-offload", "--no-kv-offload",
                "--cache-type-k", "f16", "--cache-type-v", "f16", "--flash-attn", "auto",
                "--temp", "0", "--repeat-penalty", "1", "--no-conversation",
                "--no-display-prompt"]
        if not opt.reference_warmup:
            args.append("--no-warmup")
        if opt.cpu_mask:
            args.extend(["-C", opt.cpu_mask, "--cpu-strict", "1"])
        if batch_mask:
            args.extend(["-Cb", batch_mask, "--cpu-strict-batch", "1"])
    start = time.perf_counter()
    env = None
    if engine == "PocketNPU" and getattr(opt, "lookup_width", None) is not None:
        env = dict(os.environ, POCKETNPU_LOOKAHEAD=str(opt.lookup_width))
    run = subprocess.run(args, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=240)
    wall = time.perf_counter() - start
    if run.returncode:
        raise RuntimeError(run.stderr[-1500:])
    if engine == "PocketNPU":
        d = json.loads(run.stdout)
        result = dict(lookup_drafted=d.get("lookup_drafted"), lookup_accepted=d.get("lookup_accepted"),
                      prompt_tokens=d["prompt_tokens"], generated_tokens=d["generated_tokens"],
                      stop=d["stop_reason"], ids=d["generated_token_ids"], text=d["text"].strip(),
                      prefill_tps=d["prefill_tok_per_sec"], decode_tps=d["decode_tok_per_sec"])
    else:
        result = parse_reference(run.stdout, run.stderr)
    return dict(engine=engine, command=args, wall_s=wall, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pocketnpu", default="target/release/pocketnpu.exe")
    parser.add_argument("--llama", default="llama-completion")
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--cpu-mask", help="Optional hexadecimal mask for the reference workers")
    parser.add_argument("--batch-mask", help="Hex mask for reference prefill, one thread per set bit")
    parser.add_argument("--reference-warmup", action="store_true",
                        help="Allow llama.cpp to warm up inside each process")
    parser.add_argument("--case", choices=[c[0] for c in workloads(True)], help="Only run this workload")
    parser.add_argument("--sustained", action="store_true", help="Also request a 224-token generation")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    if min(opt.threads, opt.pairs) < 1:
        parser.error("Thread and pair counts must be positive.")
    if opt.batch_mask is not None and (not re.fullmatch(r"[0-9a-fA-F]+", opt.batch_mask)
                                       or int(opt.batch_mask, 16) == 0):
        parser.error("Use a nonzero hexadecimal batch mask.")
    ref = shutil.which(opt.llama)
    if ref is None:
        parser.error("Reference CLI not found.")
    version = subprocess.run([ref, "--version"], capture_output=True, encoding="utf-8", check=True)
    hashes = {}
    for path in [opt.model, opt.pocketnpu, ref]:
        with open(path, "rb") as f:
            hashes[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    engines = ["PocketNPU", "llama.cpp"]
    report = dict(sha256=hashes, version=(version.stdout + version.stderr).strip(), runs=[], cases={})
    with opt.output.open("x", encoding="utf-8") as f:
        for engine in engines:
            trial(opt, engine, SHORT, 8)
        for i, (name, prompt, count) in enumerate(workloads(opt.sustained or opt.case == "sustained_224")):
            if opt.case and opt.case != name:
                continue
            runs, pairs = [], []
            for pair in range(opt.pairs):
                for engine in (engines if (pair+i) % 2 == 0 else engines[::-1]):
                    r = trial(opt, engine, prompt, count)
                    r.update(case=name, pair=pair+1, requested_output=count)
                    runs.append(r)
                    report["runs"].append(r)
                    print(name, engine, round(r["prefill_tps"], 2), round(r["decode_tps"], 2), flush=True)
                pairs.append(compare_pair(*runs[-2:]))
                medians = {e: {k: statistics.median(r[k] for r in runs if r["engine"] == e)
                               for k in ("prefill_tps", "decode_tps", "wall_s")} for e in engines}
                report["cases"][name] = dict(medians=medians, comparisons=pairs)
                f.seek(0)
                json.dump(report, f, indent=2)
                f.truncate()
                f.flush()


if __name__ == "__main__":
    main()
