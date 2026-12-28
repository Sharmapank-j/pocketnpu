"""Compare two PocketNPU builds and llama.cpp on the same local or Android GGUF.

Use --serial for Android and supply absolute device paths for all four files.
A three-round rotation puts each engine first, second and last once.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import time

import android_compare as android
import windows_compare as windows


ENGINES = ("baseline", "candidate", "llama.cpp")


def token_hash(ids):
    return hashlib.sha256(b"".join(x.to_bytes(4, "little") for x in ids)).hexdigest()


def fingerprints(opt):
    paths = dict(model=opt.model, baseline=opt.baseline, candidate=opt.candidate,
                 reference=opt.llama)
    if opt.serial:
        lines = android.shell(opt.serial, ["sha256sum", *paths.values()])[0].splitlines()
        hashes = [line.split()[0] for line in lines]
        if len(hashes) != len(paths) or not all(re.fullmatch("[0-9a-fA-F]{64}", h) for h in hashes):
            raise RuntimeError("Could not verify all device files")
        return dict(zip(paths, hashes))
    result = {}
    for name, path in paths.items():
        with open(path, "rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def summarize(groups):
    if not groups or not all(g["accepted"] for g in groups):
        return None
    result = {}
    for metric in ("prefill_tps", "decode_tps"):
        rates = {name: statistics.median(g["runs"][name][metric] for g in groups)
                 for name in ENGINES}
        result[metric] = dict(medians=rates, differences_pct={
            name: 100 * (rates["candidate"] / rates[name] - 1)
            for name in ("baseline", "llama.cpp") if rates[name] > 0})
    return result


def checked_group(runs):
    ref = runs["llama.cpp"]
    checks = [android.compare_pair(runs[name], ref) for name in ENGINES[:2]]
    match = runs["baseline"]["ids"] == runs["candidate"]["ids"]
    text = all(c["matched_text"] for c in checks)
    work = all(c["equal_decode_steps"] for c in checks)
    # Preserve timings, stop reasons and CPU ceilings without collecting paths,
    # prompts, continuations, serial numbers or raw token sequences.
    clean = {}
    for name, trial in runs.items():
        clean[name] = {k: v for k, v in trial.items() if k not in ("command", "text", "ids")}
        if "ids" in trial:
            clean[name]["token_ids_le_u32_sha256"] = token_hash(trial["ids"])
    return dict(order=list(runs), runs=clean, same_pocketnpu_ids=match, same_text=text,
                same_decode_work=work, accepted=match and text and work)


# A synthetic upper bound for prompt lookup, distinct from sustained prose.
LOOKUP_CASE = ("periodic_224", " Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday," * 2, 224)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "baseline", "candidate", "cpu-mask"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--llama", default="llama-completion")
    p.add_argument("--threads", required=True, type=int)
    p.add_argument("--batch-mask")
    p.add_argument("--serial")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warm-device", action="store_true",
                   help="Android CPU 6 monitoring, normal thermal status, start at <=41 C battery, stop at 42 C")
    p.add_argument("--sample-cpu6", action="store_true",
                   help="Sample the Android CPU 6 ceiling during each trial and omit process wall time")
    p.add_argument("--rest-seconds", type=int, default=0,
                   help="Idle before each measured run, including the first after warmup")
    workloads = [*android.workloads(True), LOOKUP_CASE]
    p.add_argument("--lookahead", type=int, choices=range(4), default=0,
                   help="Draft tokens for the candidate only (baseline always uses zero)")
    p.add_argument("--case", choices=[w[0] for w in workloads],
                   default="sustained_224")
    p.add_argument("--output", type=Path, required=True)
    opt = p.parse_args()
    if opt.warm_device:
        if not opt.serial:
            p.error("--warm-device requires an Android device")
        opt.sample_cpu6 = True
    if opt.sample_cpu6 and not opt.serial:
        p.error("--sample-cpu6 requires an Android device")
    if opt.rest_seconds < 0:
        p.error("--rest-seconds cannot be negative")
    if min(opt.rounds, opt.threads) < 1:
        p.error("Rounds and thread count must be positive")
    for mask in [opt.cpu_mask] + ([opt.batch_mask] if opt.batch_mask is not None else []):
        if not re.fullmatch("[0-9a-fA-F]+", mask) or not int(mask, 16):
            p.error("Use nonzero hexadecimal CPU masks")
    if opt.output.exists():
        p.error("Use a fresh report path")
    if not opt.serial:
        for name in ("llama", "baseline", "candidate"):
            path = shutil.which(getattr(opt, name))
            if not path:
                p.error(f"Cannot find {name} executable")
            setattr(opt, name, str(Path(path).resolve()))
    opt.reference_warmup = not opt.serial
    trial = android.trial if opt.serial else windows.trial
    _, prompt, count = next(w for w in workloads if w[0] == opt.case)
    groups = []
    report = dict(started=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  platform="android" if opt.serial else "windows", sha256=fingerprints(opt),
                  case=opt.case, candidate_lookahead=opt.lookahead, rounds_requested=opt.rounds, reference_threads=opt.threads,
                  cpu_mask=opt.cpu_mask, batch_mask=opt.batch_mask,
                  reference_warmup=opt.reference_warmup, groups=groups,
                  rest_seconds=opt.rest_seconds, sample_cpu6=opt.sample_cpu6)

    if opt.warm_device:
        report["warm_device"] = dict(start_max_deci_c=410, stop_deci_c=420, android_status=0)

    def run(name, text, tokens):
        if name != "llama.cpp":
            opt.pocketnpu = getattr(opt, name)
            opt.lookup_width = opt.lookahead if name == "candidate" else 0
        return trial(opt, "llama.cpp" if name == "llama.cpp" else "PocketNPU", text, tokens)

    with opt.output.open("x", encoding="utf-8") as stream:
        for name in ENGINES:
            run(name, android.SHORT, 8)
        for i in range(opt.rounds):
            pivot = i % 3
            runs = {}
            for name in ENGINES[pivot:] + ENGINES[:pivot]:
                if opt.rest_seconds:
                    time.sleep(opt.rest_seconds)
                row = run(name, prompt, count)
                row.update(pair=i + 1, requested_output=count)
                runs[name] = row
                print(i + 1, name, round(row["prefill_tps"], 2), round(row["decode_tps"], 2),
                      flush=True)
            groups.append(checked_group(runs))
            report["summary"] = summarize(groups) if len(groups) == opt.rounds else None
            stream.seek(0)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.truncate()
            stream.flush()
            if not groups[-1]["accepted"]:
                raise SystemExit("Token, text or workload mismatch. Speed comparison withheld.")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
