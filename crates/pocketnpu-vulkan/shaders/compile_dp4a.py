"""Compile PocketNPU Vulkan DP4A shaders using Android NDK shader-tools.

Lowers `pnpu_sdot4(int, int)` to SPIR-V `SPV_KHR_integer_dot_product`
`OpSDot ... PackedVectorFormat4x8Bit`, optimizes with `spirv-opt -O`, and
validates with `spirv-val --target-env vulkan1.1`.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def find_shader_tools() -> Path:
    candidates = []
    if env_sdk := os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT"):
        candidates.append(Path(env_sdk))
    if local := os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(local) / "Android" / "Sdk")
    for sdk in candidates:
        ndk_dir = sdk / "ndk"
        if ndk_dir.is_dir():
            for ndk in sorted(ndk_dir.iterdir(), reverse=True):
                st = ndk / "shader-tools" / "windows-x86_64"
                if (st / "glslc.exe").is_file():
                    return st
                st_linux = ndk / "shader-tools" / "linux-x86_64"
                if (st_linux / "glslc").is_file():
                    return st_linux
    raise RuntimeError("Android NDK shader-tools (glslc/spirv-as/spirv-val) not found")


def patch_sdot4_spvasm(spvasm: str) -> str:
    # SPIR-V layout: OpCapability -> OpExtension -> OpExtInstImport -> OpMemoryModel.
    if "OpCapability DotProduct" not in spvasm:
        m_ext = re.search(r"^\s*(?:OpExtension|%\d+\s*=\s*OpExtInstImport|OpMemoryModel)\s", spvasm, re.M)
        if not m_ext:
            raise RuntimeError("Missing SPIR-V section anchor for OpCapability")
        caps = (
            "               OpCapability DotProduct\n"
            "               OpCapability DotProductInput4x8BitPacked\n"
        )
        spvasm = spvasm[: m_ext.start()] + caps + spvasm[m_ext.start() :]
    if 'OpExtension "SPV_KHR_integer_dot_product"' not in spvasm:
        m_imp = re.search(r"^\s*(?:%\d+\s*=\s*OpExtInstImport|OpMemoryModel)\s", spvasm, re.M)
        if not m_imp:
            raise RuntimeError("Missing SPIR-V section anchor for OpExtension")
        spvasm = (
            spvasm[: m_imp.start()]
            + '               OpExtension "SPV_KHR_integer_dot_product"\n'
            + spvasm[m_imp.start() :]
        )

    # Find the OpName for pnpu_sdot4(i1;i1; and replace its body with OpSDot.
    m = re.search(r'OpName\s+(%\w+)\s+"pnpu_sdot4\(i1;i1;"', spvasm)
    if not m:
        raise RuntimeError("pnpu_sdot4(i1;i1; symbol not found in SPIR-V disassembly")
    fn_id = m.group(1)

    fn_pat = re.compile(
        rf"({re.escape(fn_id)}\s*=\s*OpFunction\s+(%\w+)\s+None\s+%\w+\s*\n)"
        rf"((?:\s*%\w+\s*=\s*OpFunctionParameter\s+%\w+\s*\n){{2}})"
        rf"(.*?)(\s*OpFunctionEnd)",
        re.DOTALL,
    )
    fm = fn_pat.search(spvasm)
    if not fm:
        raise RuntimeError(f"Could not locate function body for {fn_id}")
    ret_ty = fm.group(2)
    params = re.findall(r"(%\w+)\s*=\s*OpFunctionParameter", fm.group(3))
    if len(params) != 2:
        raise RuntimeError(f"Expected 2 parameters for {fn_id}, got {params}")

    # Parameters in glslc -O0 are pointer-to-int (%_ptr_Function_int); load both before OpSDot.
    new_body = (
        "%pnpu_sdot_lbl = OpLabel\n"
        f"%pnpu_sdot_w = OpLoad {ret_ty} {params[0]}\n"
        f"%pnpu_sdot_a = OpLoad {ret_ty} {params[1]}\n"
        f"%pnpu_sdot_r = OpSDot {ret_ty} %pnpu_sdot_w %pnpu_sdot_a PackedVectorFormat4x8Bit\n"
        "OpReturnValue %pnpu_sdot_r\n"
    )
    return spvasm[: fm.start(4)] + new_body + spvasm[fm.end(4) :]


def main() -> int:
    st = find_shader_tools()
    exe = ".exe" if os.name == "nt" else ""
    shader_dir = Path(__file__).resolve().parent
    names = [
        "quant_a_q8_k",
        "gemv_q8_0_dp4a",
        "gemm_q4_0_dp4a",
        "gemm_q4_k_dp4a",
        "gemm_q5_k_dp4a",
        "gemm_q6_k_dp4a",
    ]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name in names:
            src = shader_dir / f"{name}.comp"
            raw_spv = tmp / f"{name}.raw.spv"
            raw_asm = tmp / f"{name}.raw.spvasm"
            patched_asm = tmp / f"{name}.patched.spvasm"
            patched_spv = tmp / f"{name}.patched.spv"
            out_spv = shader_dir / f"{name}.spv"

            if "pnpu_sdot4" not in src.read_text(encoding="utf-8"):
                subprocess.run(
                    [str(st / f"glslc{exe}"), "--target-env=vulkan1.1", "-O", str(src), "-o", str(out_spv)],
                    check=True,
                )
                subprocess.run(
                    [str(st / f"spirv-val{exe}"), "--target-env", "vulkan1.1", str(out_spv)],
                    check=True,
                )
                print(f"OK {name}.spv ({out_spv.stat().st_size} bytes)")
                continue

            subprocess.run(
                [str(st / f"glslc{exe}"), "--target-env=vulkan1.1", "-O0", str(src), "-o", str(raw_spv)],
                check=True,
            )
            subprocess.run(
                [str(st / f"spirv-dis{exe}"), str(raw_spv), "-o", str(raw_asm)],
                check=True,
            )
            patched_asm.write_text(patch_sdot4_spvasm(raw_asm.read_text(encoding="utf-8")), encoding="utf-8")
            subprocess.run(
                [str(st / f"spirv-as{exe}"), "--target-env", "vulkan1.1", str(patched_asm), "-o", str(patched_spv)],
                check=True,
            )
            subprocess.run(
                [str(st / f"spirv-opt{exe}"), "-O", str(patched_spv), "-o", str(out_spv)],
                check=True,
            )
            subprocess.run(
                [str(st / f"spirv-val{exe}"), "--target-env", "vulkan1.1", str(out_spv)],
                check=True,
            )
            dis_out = subprocess.check_output(
                [str(st / f"spirv-dis{exe}"), str(out_spv)], text=True
            )
            sdot_count = dis_out.count("OpSDot ")
            if sdot_count == 0:
                raise RuntimeError(f"{name}: expected OpSDot, got {sdot_count}")
            print(f"OK {name}.spv: {out_spv.stat().st_size} bytes, OpSDot={sdot_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
