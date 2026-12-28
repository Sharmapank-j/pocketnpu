"""Compare PocketNPU and llama.cpp on one Android device using the same local GGUF."""
import argparse
import datetime
import json
import re
import shlex
import statistics
import subprocess
import time
from pathlib import Path

SHORT = "The capital of France is"
LONG = ("Read the following fictional hospital operations note. At 08:00 each morning, the North Clinic "
        "counts supplies in three rooms. Room One has 24 unopened boxes, Room Two has 18, and Room Three "
        "has 31. The team moves 7 boxes from Room Three to Room One, then logs every transfer in a shared "
        "inventory spreadsheet. No patient records are involved. Summarize the changes in three short "
        "points, then give the final total.")
CASES = [("short_32", SHORT, 32), ("short_128", SHORT, 128), ("inventory_16", LONG, 16)]


def workloads(sustained=False):
    """Keep the original cases by default. The extra decode fits context 256."""
    return CASES + [("sustained_224", SHORT, 224)] if sustained else CASES


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True, help="ADB device serial")
    parser.add_argument("--model", required=True, help="GGUF path on the device")
    parser.add_argument("--pocketnpu", required=True, help="PocketNPU executable on the device")
    parser.add_argument("--llama", required=True, help="llama-completion executable on the device")
    parser.add_argument("--threads", type=int, required=True, help="CPU threads used by llama.cpp")
    parser.add_argument("--cpu-mask", required=True, help="Hex CPU affinity mask used by llama.cpp")
    parser.add_argument("--batch-mask", help="Separate llama.cpp prefill mask, one thread per selected core")
    parser.add_argument("--case", choices=[c[0] for c in workloads(True)], help="Only run this workload")
    parser.add_argument("--sustained", action="store_true", help="Also request a 224-token generation")
    parser.add_argument("--pairs", type=int, default=2, help="Number of alternating pairs per case")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file for raw and aggregate results")
    opt = parser.parse_args()
    if opt.pairs < 1 or opt.threads < 1 or not re.fullmatch(r"[0-9a-fA-F]+", opt.cpu_mask):
        parser.error("Use positive pair and thread counts and a hex CPU mask.")
    if opt.batch_mask and (not re.fullmatch(r"[0-9a-fA-F]+", opt.batch_mask)
                           or int(opt.batch_mask, 16) == 0):
        parser.error("Use a nonzero hex batch mask.")
    if opt.output.exists():
        parser.error("Choose a new output path to preserve previous measurements.")
    return opt


def shell(serial, args, timeout=180):
    cmd = ["adb", "-s", serial, "shell", "-T", shlex.join(args)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited {result.returncode}: {result.stderr[-1500:]}")
    return result.stdout, result.stderr


def sample_cpu6(serial, args):
    """Read the POCO big-core policy ceiling during inference without changing it."""
    # Pass each argument separately. Prompts and model names must never become shell source.
    monitor = (
        '"$@" & job=$!; while kill -0 "$job" 2>/dev/null; do '
        'cap=$(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq) || cap=unknown; '
        'echo "__PNPU_CPU6_${cap}__" >&2; sleep 1; done; wait "$job"'
    )
    stdout, stderr = shell(serial, ["sh", "-c", monitor, "pnpu-sampler", *args])
    marker = r"__PNPU_CPU6_([0-9]+|unknown)__"
    values = re.findall(marker, stderr)
    if not values or any(v == "unknown" or int(v) <= 0 for v in values):
        raise RuntimeError("CPU 6 frequency ceiling is unavailable on this device")
    return stdout, re.sub(marker, "", stderr), [int(v) for v in values]


def warm_ready(state):
    """Admission only. Android remains in control of clock limits and thermal policy."""
    return (state["android_thermal_status"] == 0
            and 0 < state["battery_deci_c"] <= 410
            and state["cpu6_cap_khz"] > 0)


def warm_state(serial):
    # App access to power_supply is often restricted. Read Android's reported
    # battery temperature (tenths of a degree), never a CPU die temperature.
    bat = shell(serial, ["dumpsys", "battery"], 8)[0]
    thermal = shell(serial, ["dumpsys", "thermalservice"], 8)[0]
    cap = shell(serial, ["cat", "/sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq"], 8)[0]
    temp = re.search(r"(?m)^\s*temperature:\s*(\d+)\s*$", bat)
    status = re.search(r"(?m)^\s*Thermal Status:\s*(\d+)\s*$", thermal)
    if not temp or not status or not cap.strip().isdigit() or int(cap) <= 0:
        raise RuntimeError("Warm-device mode requires battery, Android thermal and CPU 6 readings")
    return dict(battery_deci_c=int(temp[1]), android_thermal_status=int(status[1]),
                cpu6_cap_khz=int(cap))


def warm_start(serial):
    for i in range(10):
        state = warm_state(serial)
        if warm_ready(state):
            return state
        if i < 9:
            time.sleep(12)
    raise RuntimeError(f"Waiting for normal status and battery at or below 41 C timed out: {state}")


def warm_trial(serial, args):
    """Monitor only the benchmark child. Never adjust OS limits or governor settings."""
    monitor = r'''
        "$@" & job=$!
        while kill -0 "$job" 2>/dev/null; do
            cap=$(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq)
            temp=$(dumpsys battery | sed -n 's/^[[:space:]]*temperature:[[:space:]]*//p')
            status=$(dumpsys thermalservice | sed -n 's/^[[:space:]]*Thermal Status:[[:space:]]*//p')
            if ! { [ "$temp" -gt 0 ] && [ "$temp" -lt 420 ] &&
                   [ "$status" = 0 ] && [ "$cap" -gt 0 ]; } 2>/dev/null; then
                echo "Stopped warm benchmark: battery=$temp status=$status ceiling=$cap" >&2
                kill -TERM "$job" 2>/dev/null
                wait "$job"
                exit 42
            fi
            echo "__PNPU_WARM_${cap}_${temp}__" >&2
            sleep 1
        done
        wait "$job"
    '''
    out, err = shell(serial, ["sh", "-c", monitor, "pnpu-warm", *args])
    marker = r"__PNPU_WARM_(\d+)_(\d+)__"
    samples = [(int(c), int(t)) for c, t in re.findall(marker, err)]
    if not samples or any(c <= 0 or not 0 < t < 420 for c, t in samples):
        raise RuntimeError("Invalid warm benchmark sample")
    return out, re.sub(marker, "", err), dict(cpu6_cap_samples_khz=[c for c, _ in samples],
                                              battery_samples_deci_c=[t for _, t in samples])


def telemetry(serial):
    values = {}
    for name, path in (("cpu6_cap_khz", "/sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq"),
                       ("battery_deci_c", "/sys/class/power_supply/battery/temp")):
        try:
            values[name] = int(shell(serial, ["cat", path], 8)[0].strip())
        except (ValueError, RuntimeError, subprocess.TimeoutExpired):
            values[name] = None
    return values


def parse_reference(stdout, stderr):
    log = stderr + "\n" + stdout
    def perf(label, unit):
        match = re.search(label + r"\s*=\s*([\d.]+) ms\s*/\s*(\d+) " + unit
                          + r".*?,\s*([\d.]+) tokens per second", log)
        if not match:
            raise ValueError("Missing llama.cpp timing for " + label + "\n" + log[-1400:])
        return float(match[1]), int(match[2]), float(match[3])

    pp_ms, prompt_tokens, pp_rate = perf(r"prompt eval time", "tokens")
    tg_ms, steps, tg_rate = perf(r"(?<!prompt )\beval time", "runs?")
    # adb shell v2 normally separates the generated text and diagnostic streams.
    # On older setups with merged streams the generated text follows the n_ctx line.
    reply = stdout
    if "common_perf_print:" in stdout:
        started = re.search(r"(?m)^.*\bI generate: n_ctx = [^\n]+\n", stdout)
        if not started:
            raise ValueError("Unexpected llama.cpp output framing")
        reply = stdout[started.end():].split("I common_perf_print:", 1)[0]
        reply = re.sub(r"(?m)^[\d.]+\s+[IWE]\s*$", "", reply)
        reply = re.sub(r"(?m)^\d+\.\d+\.\d+\.\d+\s*\Z", "", reply)
    return dict(prompt_tokens=prompt_tokens, decode_steps=steps, prefill_ms=pp_ms, decode_ms=tg_ms,
                prefill_tps=pp_rate, decode_tps=tg_rate, text=reply.strip())


def trial(opt, engine, prompt, count):
    if engine == "PocketNPU":
        args = [opt.pocketnpu, "run", "--model", opt.model, "--raw", "--prompt", prompt,
                "--max-tokens", str(count), "--ctx", "256", "--temp", "0", "--repeat-penalty", "1",
                "--kv", "f16", "--json"]
    else:
        batch_threads = opt.threads
        affinity = ["taskset", opt.cpu_mask, opt.llama]
        if opt.batch_mask:
            batch_threads = int(opt.batch_mask, 16).bit_count()
            affinity = [opt.llama, "-C", opt.cpu_mask, "-Cb", opt.batch_mask,
                        "--cpu-strict", "1", "--cpu-strict-batch", "1"]
        args = affinity + ["-t", str(opt.threads), "-tb", str(batch_threads),
                "-m", opt.model, "-p", prompt, "-n", str(count), "-c", "256", "-ngl", "0",
                "--cache-type-k", "f16", "--cache-type-v", "f16", "--flash-attn", "auto",
                "--temp", "0", "--repeat-penalty", "1", "--no-conversation",
                "--no-display-prompt", "--no-warmup"]
    if engine == "PocketNPU" and getattr(opt, "lookup_width", None) is not None:
        args = ["env", f"POCKETNPU_LOOKAHEAD={opt.lookup_width}", *args]
    warm = getattr(opt, "warm_device", False)
    before = warm_start(opt.serial) if warm else telemetry(opt.serial)
    start = time.perf_counter()
    if warm:
        stdout, stderr, timing = warm_trial(opt.serial, args)
    elif getattr(opt, "sample_cpu6", False):
        stdout, stderr, samples = sample_cpu6(opt.serial, args)
        # The final polling sleep can delay shell exit by up to one second.
        timing = dict(cpu6_cap_samples_khz=samples)
    else:
        stdout, stderr = shell(opt.serial, args)
        timing = dict(wall_s=time.perf_counter() - start)
    if engine == "PocketNPU":
        payload = json.loads(stdout)
        data = payload.get("generation", payload)
        result = dict(lookup_drafted=data.get("lookup_drafted"), lookup_accepted=data.get("lookup_accepted"),
                      prompt_tokens=data["prompt_tokens"], generated_tokens=data["generated_tokens"],
                      stop=data["stop_reason"], ids=data["generated_token_ids"], text=data["text"].strip(),
                      stripe_bytes=data.get("stripe_bytes", 0), stripe_setup_ms=data.get("stripe_setup_ms", 0.0),
                      thermal_regime=data.get("thermal_regime"),
                      thermal_throttle_events=data.get("thermal_throttle_events"),
                      ttft_ms=data["ttft_ms"], prefill_ms=data["prefill_ms"], prefill_tps=data["prefill_tok_per_sec"],
                      decode_ms=data["decode_ms"], decode_tps=data["decode_tok_per_sec"])
    else:
        result = parse_reference(stdout, stderr)
    after = warm_state(opt.serial) if warm else telemetry(opt.serial)
    if warm and (after["android_thermal_status"] != 0 or not 0 < after["battery_deci_c"] < 420):
        raise RuntimeError(f"Warm benchmark ended outside thermal limits: {after}")
    return dict(engine=engine, command=shlex.join(args), **timing, before=before, after=after, **result)


def compare_pair(left, right):
    """Compare trimmed display strings, keeping token counts and text agreement separate."""
    runs = {r["engine"]: r for r in (left, right)}
    engine, reference = runs["PocketNPU"], runs["llama.cpp"]
    a, b = engine["text"], reference["text"]
    # llama-completion appends a display marker on early EOS. Preserve the
    # original output in runs and only exclude the marker when both engines
    # stopped early at the same step. Never trim arbitrary generated suffixes.
    eos = (engine["stop"] == "eos" and b.endswith(" [end of text]")
           and engine["generated_tokens"] == reference["decode_steps"]
           and reference["decode_steps"] < engine["requested_output"] - 1)
    if eos:
        b = b.removesuffix(" [end of text]").rstrip()
    prefix = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    # A full-length greedy run performs one fewer decode than emitted tokens.
    same_work = (engine["prompt_tokens"] == reference["prompt_tokens"]
                 and engine["stop"] == "max_tokens"
                 and engine["generated_tokens"] == engine["requested_output"]
                 and engine["generated_tokens"] - 1 == reference["decode_steps"])
    equal_steps = same_work or (eos and engine["prompt_tokens"] == reference["prompt_tokens"])
    return dict(pair=engine["pair"], matched_text=a == b, equal_full_workload=same_work,
                matched_early_eos=eos, equal_decode_steps=equal_steps,
                shared_characters=prefix, first_difference=None if a == b else prefix,
                pocketnpu_next=a[prefix:prefix+32], llama_next=b[prefix:prefix+32],
                decode_ratio=engine["decode_tps"] / reference["decode_tps"]
                if equal_steps and reference["decode_tps"] > 0 else None)


def main():
    opt = options()
    engines = ["PocketNPU", "llama.cpp"]
    device = shell(opt.serial, ["getprop", "ro.product.model"])[0].strip()
    hashes = shell(opt.serial, ["sha256sum", opt.model, opt.pocketnpu, opt.llama])[0].strip()
    report = dict(started=datetime.datetime.now(datetime.timezone.utc).isoformat(), device=device, sha256=hashes,
                  warmup="One fresh process per engine at eight output tokens; new processes for each measured run.",
                  cases={}, runs=[])
    # Persist completed runs even if the cable is disconnected partway through.
    with opt.output.open("x", encoding="utf-8") as f:
        def checkpoint():
            f.seek(0)
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.truncate()
            f.flush()

        checkpoint()
        for engine in engines:
            trial(opt, engine, SHORT, 8)
        for i, (name, prompt, tokens) in enumerate(workloads(opt.sustained or opt.case == "sustained_224")):
            if opt.case and opt.case != name:
                continue
            case_runs = []
            for pair in range(opt.pairs):
                order = engines if (pair+i) % 2 == 0 else engines[::-1]
                for engine in order:
                    result = trial(opt, engine, prompt, tokens)
                    result.update(case=name, pair=pair+1, requested_output=tokens)
                    case_runs.append(result)
                    report["runs"].append(result)
                    checkpoint()
                    print(f'{name} pair {pair+1} {engine}: {result["decode_tps"]:.2f} decode tok/s', flush=True)
            medians = {engine: {metric: statistics.median(r[metric] for r in case_runs if r["engine"] == engine)
                                for metric in ("prefill_tps", "decode_tps", "wall_s")} for engine in engines}
            comparisons = [compare_pair(*case_runs[j:j+2]) for j in range(0, len(case_runs), 2)]
            matches = sum(c["matched_text"] for c in comparisons)
            report["cases"][name] = dict(medians=medians, matching_displayed_outputs=matches,
                                         pairs=opt.pairs, comparisons=comparisons)
            checkpoint()
    print(json.dumps(report["cases"], indent=2))


if __name__ == "__main__":
    main()

