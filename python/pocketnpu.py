"""Zero-dependency Python ctypes SDK for PocketNPU (`include/pocketnpu.h`)."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

_TOKEN_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


def _find_library(explicit_path: str | None = None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"PocketNPU shared library not found at {p}")

    env_path = os.environ.get("POCKETNPU_LIB")
    if env_path and Path(env_path).is_file():
        return Path(env_path).resolve()

    module_dir = Path(__file__).resolve().parent
    lib_names = (
        ["pocketnpu_jni.dll", "libpocketnpu_jni.dll"]
        if sys.platform == "win32"
        else (["libpocketnpu_jni.dylib"] if sys.platform == "darwin" else ["libpocketnpu_jni.so"])
    )
    # SDK archives place the shared library next to this module.
    target = module_dir.parent / "target"
    for directory in (module_dir, target / "release", target / "debug"):
        for name in lib_names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        "Could not locate pocketnpu_jni shared library. Build with `cargo build --release -p pocketnpu-jni` "
        "or set POCKETNPU_LIB."
    )


class PocketNPUSession:
    """Reusable stateful PocketNPU session (supports streaming, cancellation, embeddings & metrics)."""

    def __init__(self, api: "PocketNPU", handle: int) -> None:
        self._api = api
        self._handle = handle

    def __enter__(self) -> "PocketNPUSession":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        raw: bool = False,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: int = 42,
        on_token: Callable[[str], bool | None] | None = None,
    ) -> dict[str, Any]:
        if not self._handle:
            raise RuntimeError("PocketNPUSession is closed")
        req = {
            "prompt": prompt,
            "system": system,
            "raw": raw,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "seed": seed,
        }
        payload = json.dumps(req).encode("utf-8")
        if on_token is None:
            ptr = self._api._lib.pocketnpu_session_generate_json(self._handle, payload)
            return self._api._consume_json_ptr(ptr)

        def _cb(token_bytes: bytes | None, _user_data: int | None) -> int:
            if token_bytes is None:
                return 0
            res = on_token(token_bytes.decode("utf-8", errors="replace"))
            return 1 if res is False else 0

        cb_ref = _TOKEN_CB_TYPE(_cb)
        ptr = self._api._lib.pocketnpu_session_generate_stream(
            self._handle, payload, cb_ref, None
        )
        return self._api._consume_json_ptr(ptr)

    def embed(self, text: str, normalize: bool = True) -> dict[str, Any]:
        if not self._handle:
            raise RuntimeError("PocketNPUSession is closed")
        ptr = self._api._lib.pocketnpu_session_embed_json(
            self._handle, text.encode("utf-8"), 1 if normalize else 0
        )
        return self._api._consume_json_ptr(ptr)

    def metrics(self) -> dict[str, Any]:
        if not self._handle:
            raise RuntimeError("PocketNPUSession is closed")
        ptr = self._api._lib.pocketnpu_session_metrics_json(self._handle)
        return self._api._consume_json_ptr(ptr)

    def cancel(self) -> None:
        if self._handle:
            self._api._lib.pocketnpu_session_cancel(self._handle)

    def close(self) -> None:
        if self._handle:
            self._api._lib.pocketnpu_session_free(self._handle)
            self._handle = 0


class PocketNPU:
    """Zero-dependency ctypes wrapper around the PocketNPU C ABI (`include/pocketnpu.h`)."""

    def __init__(self, lib_path: str | None = None) -> None:
        self.lib_path = _find_library(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))

        self._lib.pocketnpu_version.argtypes = []
        self._lib.pocketnpu_version.restype = ctypes.c_char_p

        self._lib.pocketnpu_last_error_copy.argtypes = []
        self._lib.pocketnpu_last_error_copy.restype = ctypes.c_void_p

        self._lib.pocketnpu_hw_report_json.argtypes = []
        self._lib.pocketnpu_hw_report_json.restype = ctypes.c_void_p

        self._lib.pocketnpu_backends_json.argtypes = []
        self._lib.pocketnpu_backends_json.restype = ctypes.c_void_p

        self._lib.pocketnpu_inspect_model_json.argtypes = [ctypes.c_char_p]
        self._lib.pocketnpu_inspect_model_json.restype = ctypes.c_void_p

        self._lib.pocketnpu_bench_quant_json.argtypes = [ctypes.c_uint8]
        self._lib.pocketnpu_bench_quant_json.restype = ctypes.c_void_p

        self._lib.pocketnpu_bench_vulkan_json.argtypes = []
        self._lib.pocketnpu_bench_vulkan_json.restype = ctypes.c_void_p

        self._lib.pocketnpu_generate_json.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
        ]
        self._lib.pocketnpu_generate_json.restype = ctypes.c_void_p

        self._lib.pocketnpu_session_open.argtypes = [ctypes.c_char_p]
        self._lib.pocketnpu_session_open.restype = ctypes.c_void_p

        self._lib.pocketnpu_session_generate_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.pocketnpu_session_generate_json.restype = ctypes.c_void_p

        self._lib.pocketnpu_session_generate_stream.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            _TOKEN_CB_TYPE,
            ctypes.c_void_p,
        ]
        self._lib.pocketnpu_session_generate_stream.restype = ctypes.c_void_p

        self._lib.pocketnpu_session_cancel.argtypes = [ctypes.c_void_p]
        self._lib.pocketnpu_session_cancel.restype = None

        self._lib.pocketnpu_session_embed_json.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint8,
        ]
        self._lib.pocketnpu_session_embed_json.restype = ctypes.c_void_p

        self._lib.pocketnpu_session_metrics_json.argtypes = [ctypes.c_void_p]
        self._lib.pocketnpu_session_metrics_json.restype = ctypes.c_void_p

        self._lib.pocketnpu_session_free.argtypes = [ctypes.c_void_p]
        self._lib.pocketnpu_session_free.restype = None

        self._lib.pocketnpu_free_string.argtypes = [ctypes.c_void_p]
        self._lib.pocketnpu_free_string.restype = None

    def _consume_json_ptr(self, ptr: int | None) -> dict[str, Any]:
        if not ptr:
            raise RuntimeError("PocketNPU C API returned NULL")
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            if raw is None:
                raise RuntimeError("PocketNPU C API returned empty C string")
            return json.loads(raw.decode("utf-8"))
        finally:
            self._lib.pocketnpu_free_string(ptr)

    def version(self) -> str:
        raw = self._lib.pocketnpu_version()
        return raw.decode("utf-8") if raw else "unknown"

    def last_error(self) -> str | None:
        ptr = self._lib.pocketnpu_last_error_copy()
        if not ptr:
            return None
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            return raw.decode("utf-8") if raw else None
        finally:
            self._lib.pocketnpu_free_string(ptr)

    def hw_report(self) -> dict[str, Any]:
        return self._consume_json_ptr(self._lib.pocketnpu_hw_report_json())

    def backends(self) -> dict[str, Any]:
        return self._consume_json_ptr(self._lib.pocketnpu_backends_json())

    def inspect_model(self, config_or_path: str | dict[str, Any]) -> dict[str, Any]:
        arg = json.dumps(config_or_path) if isinstance(config_or_path, dict) else config_or_path
        return self._consume_json_ptr(self._lib.pocketnpu_inspect_model_json(arg.encode("utf-8")))

    def bench_quant(self, quick: bool = True) -> dict[str, Any]:
        return self._consume_json_ptr(self._lib.pocketnpu_bench_quant_json(1 if quick else 0))

    def bench_vulkan(self) -> dict[str, Any]:
        return self._consume_json_ptr(self._lib.pocketnpu_bench_vulkan_json())

    def open_session(self, config: dict[str, Any]) -> PocketNPUSession:
        handle = self._lib.pocketnpu_session_open(json.dumps(config).encode("utf-8"))
        if not handle:
            raise RuntimeError(self.last_error() or "Failed to open PocketNPU session")
        return PocketNPUSession(self, handle)

    def generate(
        self,
        prompt: str,
        model_path: str | None = None,
        max_tokens: int = 64,
        context_len: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        m_bytes = model_path.encode("utf-8") if model_path else None
        p_bytes = prompt.encode("utf-8")
        ptr = self._lib.pocketnpu_generate_json(
            m_bytes,
            p_bytes,
            ctypes.c_uint32(max(1, max_tokens)),
            ctypes.c_uint32(max(16, context_len)),
            ctypes.c_float(temperature),
        )
        return self._consume_json_ptr(ptr)


if __name__ == "__main__":
    npu = PocketNPU()
    print(f"PocketNPU C ABI version: {npu.version()} ({npu.lib_path})")
    hw = npu.hw_report()
    print("HW CPU:", hw.get("profile", {}).get("cpu", {}).get("arch"), hw.get("profile", {}).get("cpu", {}).get("brand"))
    backends = npu.backends()
    print("Active CPU backend:", backends.get("active_cpu_backend"))
    vk = npu.bench_vulkan()
    vk_rep = vk.get("report", {})
    print(
        "Vulkan:",
        vk_rep.get("available"),
        vk_rep.get("device_name"),
        "crossover_m=",
        vk_rep.get("crossover_m"),
    )
    gen = npu.generate("hello python", max_tokens=4, context_len=32, temperature=0.0)
    rep = gen.get("report", {})
    print(
        "Synthetic gen tokens:",
        rep.get("generated_tokens"),
        "thermal:",
        rep.get("thermal_regime"),
    )
