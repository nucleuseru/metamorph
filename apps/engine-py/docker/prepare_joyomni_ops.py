#!/usr/bin/env python3
"""Prepare an isolated copy of vendor joyomni_ops for low-memory Docker builds.

Splits the monolithic csrc/fp8_gemm.cu translation unit into per-architecture,
per-dtype, per-bias compilation units using compile-time ``if constexpr``
specialization, rewrites setup.py accordingly, and optionally creates a thin
CUDA_HOME wrapper whose nvcc filters ``-gencode`` flags to match each split
file's target SM family.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

CANONICAL_FAMILIES: tuple[str, ...] = ("89", "90", "100", "120")

DISPATCH_PRIORITY: tuple[tuple[str, str], ...] = (
    ("120", "sm_version >= 120"),
    ("100", "sm_version >= 100 && sm_version < 120"),
    ("90", "sm_version >= 90 && sm_version < 100"),
    ("89", "sm_version == 89"),
)

DTYPES: tuple[tuple[str, str], ...] = (
    ("bf16", "cutlass::bfloat16_t"),
    ("fp16", "cutlass::half_t"),
)

BIAS_MODES: tuple[tuple[str, str], ...] = (
    ("bias", "true"),
    ("nobias", "false"),
)

SM89_MARKER = "#if defined CUDA_VERSION && CUDA_VERSION >= 12040\n"
SM90_MARKER = "#if defined CUDA_VERSION && CUDA_VERSION >= 12000\n"
SM100_MARKER = "#if defined CUDA_VERSION && CUDA_VERSION >= 12080\n"
SM120_MARKER = (
    "template <\n"
    "    typename ElementType,\n"
    "    typename OutElementType,\n"
    "    typename AccumElementType,\n"
    "    typename CTAShape,\n"
    "    typename ClusterShape,\n"
    "    typename MainloopScheduleType,\n"
    "    typename EpilogueScheduleType,\n"
    "    typename TileSchedulerType = void,\n"
    "    bool WithBias = false>\n"
    "struct DeviceGemmFp8RowwiseSm120 {\n"
)
DISPATCH_MARKER = "torch::Tensor fp8_scaled_mm_impl(\n"
SM_VERSION_ANCHOR = "  auto sm_version = getSMVersion();\n"
NAMESPACE_ANCHOR = "namespace joyomni_ops {\n"


@dataclass(frozen=True)
class FamilySpec:
    """Metadata and template transformation rules for one SM family."""

    family: str
    min_cuda_ver: int
    dispatch_bias_old: str
    dispatch_bias_new: str


FAMILY_SPECS: dict[str, FamilySpec] = {
    "89": FamilySpec(
        family="89",
        min_cuda_ver=12040,
        dispatch_bias_old=(
            "template <typename OutType, typename CtaShape, typename WarpShape, int Stages>\n"
            "void sm89_fp8_dispatch_bias("
        ),
        dispatch_bias_new=(
            "template <typename OutType, bool WithBias, "
            "typename CtaShape, typename WarpShape, int Stages>\n"
            "void sm89_fp8_dispatch_bias("
        ),
    ),
    "90": FamilySpec(
        family="90",
        min_cuda_ver=12000,
        dispatch_bias_old=(
            "template <\n"
            "    typename OutType,\n"
            "    typename CTAShape,\n"
            "    typename ClusterShape,\n"
            "    typename MainloopScheduleType,\n"
            "    typename TileSchedulerType>\n"
            "void sm90_fp8_dispatch_bias("
        ),
        dispatch_bias_new=(
            "template <\n"
            "    typename OutType,\n"
            "    bool WithBias,\n"
            "    typename CTAShape,\n"
            "    typename ClusterShape,\n"
            "    typename MainloopScheduleType,\n"
            "    typename TileSchedulerType>\n"
            "void sm90_fp8_dispatch_bias("
        ),
    ),
    "100": FamilySpec(
        family="100",
        min_cuda_ver=12080,
        dispatch_bias_old="template <typename OutType>\nvoid sm100_fp8_dispatch_bias(",
        dispatch_bias_new=(
            "template <typename OutType, bool WithBias>\nvoid sm100_fp8_dispatch_bias("
        ),
    ),
    "120": FamilySpec(
        family="120",
        min_cuda_ver=12080,
        dispatch_bias_old="template <typename OutType>\nvoid sm120_fp8_dispatch_bias(",
        dispatch_bias_new=(
            "template <typename OutType, bool WithBias>\nvoid sm120_fp8_dispatch_bias("
        ),
    ),
}


def parse_cuda_archs(cuda_archs: str) -> list[str]:
    """Parse semicolon-separated CUDA arch tokens into canonical SM family keys."""
    stripped = cuda_archs.strip()
    if not stripped:
        return list(CANONICAL_FAMILIES)

    selected: set[str] = set()
    for raw_token in stripped.split(";"):
        token = raw_token.strip()
        if not token:
            continue
        match = re.fullmatch(r"(\d+)[a-zA-Z]*", token)
        if not match:
            raise ValueError(f"Invalid CUDA arch token: {token!r}")
        sm_num = int(match.group(1))
        if sm_num == 89:
            selected.add("89")
        elif 90 <= sm_num <= 99:
            selected.add("90")
        elif 100 <= sm_num <= 119:
            selected.add("100")
        elif sm_num >= 120:
            selected.add("120")

    return [family for family in CANONICAL_FAMILIES if family in selected]


def _find_unique(text: str, marker: str, label: str, *, start: int = 0) -> int:
    """Locate a unique marker in text or raise ValueError."""
    idx = text.find(marker, start)
    if idx < 0:
        raise ValueError(f"Missing anchor for {label}: {marker!r}")
    if text.find(marker, idx + len(marker)) >= 0:
        raise ValueError(f"Ambiguous anchor for {label}: {marker!r}")
    return idx


def _replace_exact(text: str, old: str, new: str, expected_count: int, label: str) -> str:
    """Replace an exact expected number of occurrences or raise ValueError."""
    count = text.count(old)
    if count != expected_count:
        raise ValueError(
            f"Expected {expected_count} occurrence(s) of {label}, found {count}: {old!r}"
        )
    return text.replace(old, new)


def _sub_min(text: str, pattern: str, repl: str, min_count: int, label: str) -> str:
    """Apply a regex substitution and verify at least min_count matches."""
    updated, count = re.subn(pattern, repl, text)
    if count < min_count:
        raise ValueError(
            f"Expected at least {min_count} match(es) for {label}, found {count}: {pattern!r}"
        )
    return updated


def _transform_arch_block(block: str, spec: FamilySpec) -> str:
    """Specialize a single SM family block on compile-time ``bool WithBias``."""
    family = spec.family
    transformed = _replace_exact(
        block,
        spec.dispatch_bias_old,
        spec.dispatch_bias_new,
        1,
        f"sm{family}_fp8_dispatch_bias signature",
    )
    transformed = _replace_exact(
        transformed,
        "  if (bias) {\n",
        "  if constexpr (WithBias) {\n",
        1,
        f"sm{family} runtime bias branch",
    )
    transformed = _replace_exact(
        transformed,
        f"template <typename OutType>\nvoid sm{family}_fp8_dispatch_shape(",
        f"template <typename OutType, bool WithBias>\nvoid sm{family}_fp8_dispatch_shape(",
        1,
        f"sm{family}_fp8_dispatch_shape signature",
    )
    return _sub_min(
        transformed,
        rf"(sm{family}_fp8_dispatch_bias<\s*)OutType\b",
        r"\1OutType, WithBias",
        1,
        f"sm{family}_fp8_dispatch_bias call sites",
    )


def _render_cu_tu(
    spec: FamilySpec,
    dtype_tag: str,
    cutlass_type: str,
    bias_tag: str,
    with_bias: str,
) -> str:
    """Render one specialized CUDA translation unit for a (family, dtype, bias) slice."""
    family = spec.family
    fn_name = f"fp8_sm{family}_{dtype_tag}_{bias_tag}"
    return (
        f'#include "fp8_gemm_sm{family}.cuh"\n\n'
        "namespace joyomni_ops_detail {\n"
        f"void {fn_name}(\n"
        "    torch::Tensor& out,\n"
        "    const torch::Tensor& a,\n"
        "    const torch::Tensor& b,\n"
        "    const torch::Tensor& scales_a,\n"
        "    const torch::Tensor& scales_b,\n"
        "    const c10::optional<torch::Tensor>& bias) {\n"
        f"#if defined CUDA_VERSION && CUDA_VERSION >= {spec.min_cuda_ver}\n"
        f"  sm{family}_fp8_dispatch_shape<{cutlass_type}, {with_bias}>("
        "out, a, b, scales_a, scales_b, bias);\n"
        "#else\n"
        f'  TORCH_CHECK_NOT_IMPLEMENTED(false, "fp8_scaled_mm sm{family} '
        f'requires CUDA >= {spec.min_cuda_ver}");\n'
        "#endif\n"
        "}\n"
        "}  // namespace joyomni_ops_detail\n"
    )


def _render_dispatch_cpp(enabled_families: list[str], dispatch_tail: str) -> str:
    """Render the CUTLASS-free C++ dispatch wrapper preserving upstream validation."""
    idx_sm_version = _find_unique(dispatch_tail, SM_VERSION_ANCHOR, "getSMVersion anchor")
    idx_namespace = _find_unique(
        dispatch_tail, NAMESPACE_ANCHOR, "namespace joyomni_ops anchor", start=idx_sm_version
    )
    if "TORCH_CHECK_NOT_IMPLEMENTED" not in dispatch_tail[idx_sm_version:idx_namespace]:
        raise ValueError("Missing TORCH_CHECK_NOT_IMPLEMENTED guard in fp8_scaled_mm_impl")

    validation_prefix = dispatch_tail[: idx_sm_version + len(SM_VERSION_ANCHOR)]
    namespace_suffix = dispatch_tail[idx_namespace:]

    forward_decls: list[str] = ["namespace joyomni_ops_detail {"]
    for family in enabled_families:
        for dtype_tag, _ in DTYPES:
            for bias_tag, _ in BIAS_MODES:
                forward_decls.extend(
                    [
                        f"void fp8_sm{family}_{dtype_tag}_{bias_tag}(",
                        "    torch::Tensor& out,",
                        "    const torch::Tensor& a,",
                        "    const torch::Tensor& b,",
                        "    const torch::Tensor& scales_a,",
                        "    const torch::Tensor& scales_b,",
                        "    const c10::optional<torch::Tensor>& bias);",
                    ]
                )
    forward_decls.append("}  // namespace joyomni_ops_detail")

    enabled_set = set(enabled_families)
    dispatch_branches: list[str] = []
    for family, cond in DISPATCH_PRIORITY:
        if family not in enabled_set:
            continue
        dispatch_branches.extend(
            [
                f"  if ({cond}) {{",
                "    if (out_dtype == torch::kBFloat16) {",
                "      if (bias) {",
                f"        joyomni_ops_detail::fp8_sm{family}_bf16_bias("
                "out, mat_a, mat_b, scales_a, scales_b, bias);",
                "      } else {",
                f"        joyomni_ops_detail::fp8_sm{family}_bf16_nobias("
                "out, mat_a, mat_b, scales_a, scales_b, bias);",
                "      }",
                "    } else {",
                "      if (bias) {",
                f"        joyomni_ops_detail::fp8_sm{family}_fp16_bias("
                "out, mat_a, mat_b, scales_a, scales_b, bias);",
                "      } else {",
                f"        joyomni_ops_detail::fp8_sm{family}_fp16_nobias("
                "out, mat_a, mat_b, scales_a, scales_b, bias);",
                "      }",
                "    }",
                "    return out;",
                "  }",
            ]
        )

    parts = [
        "#include <torch/all.h>\n\n",
        '#include "joyomni_ops.h"\n\n',
        "\n".join(forward_decls),
        "\n\n",
        validation_prefix,
        "\n",
        "\n".join(dispatch_branches),
        "\n",
        '  TORCH_CHECK_NOT_IMPLEMENTED(false, "No implemented fp8_scaled_mm '
        'for current compute capability: ", sm_version);\n',
        "}\n\n",
        namespace_suffix,
    ]
    return "".join(parts)


def split_fp8_gemm(ops_dir: Path, enabled_families: list[str]) -> list[str]:
    """Split csrc/fp8_gemm.cu and update setup.py inside ``ops_dir``."""
    csrc_dir = ops_dir / "csrc"
    fp8_cu = csrc_dir / "fp8_gemm.cu"
    setup_py = ops_dir / "setup.py"
    if not fp8_cu.is_file():
        raise FileNotFoundError(f"Missing {fp8_cu}")
    if not setup_py.is_file():
        raise FileNotFoundError(f"Missing {setup_py}")

    src = fp8_cu.read_text(encoding="utf-8")
    idx_dispatch = _find_unique(src, DISPATCH_MARKER, "fp8_scaled_mm_impl")
    arch_section = src[:idx_dispatch]
    idx_sm89 = _find_unique(arch_section, SM89_MARKER, "SM89 section")
    idx_sm90 = _find_unique(arch_section, SM90_MARKER, "SM90 section", start=idx_sm89)
    idx_sm100 = _find_unique(arch_section, SM100_MARKER, "SM100 section", start=idx_sm90)
    idx_sm120 = _find_unique(arch_section, SM120_MARKER, "SM120 struct", start=idx_sm100)

    preamble = arch_section[:idx_sm89]
    (csrc_dir / "fp8_gemm_common.cuh").write_text("#pragma once\n" + preamble, encoding="utf-8")

    raw_blocks = {
        "89": arch_section[idx_sm89:idx_sm90],
        "90": arch_section[idx_sm90:idx_sm100],
        "100": (
            "#if defined CUDA_VERSION && CUDA_VERSION >= 12080\n"
            + arch_section[idx_sm100 + len(SM100_MARKER) : idx_sm120]
            + "#endif\n"
        ),
        "120": "#if defined CUDA_VERSION && CUDA_VERSION >= 12080\n" + arch_section[idx_sm120:],
    }

    generated_sources: list[str] = ["csrc/fp8_gemm_dispatch.cpp"]
    for family in enabled_families:
        spec = FAMILY_SPECS[family]
        transformed_block = _transform_arch_block(raw_blocks[family], spec)
        (csrc_dir / f"fp8_gemm_sm{family}.cuh").write_text(
            f'#pragma once\n#include "fp8_gemm_common.cuh"\n\n{transformed_block}',
            encoding="utf-8",
        )
        for dtype_tag, cutlass_type in DTYPES:
            for bias_tag, with_bias in BIAS_MODES:
                rel_path = f"csrc/fp8_gemm_sm{family}_{dtype_tag}_{bias_tag}.cu"
                (ops_dir / rel_path).write_text(
                    _render_cu_tu(spec, dtype_tag, cutlass_type, bias_tag, with_bias),
                    encoding="utf-8",
                )
                generated_sources.append(rel_path)

    dispatch_cpp = _render_dispatch_cpp(enabled_families, src[idx_dispatch:])
    (csrc_dir / "fp8_gemm_dispatch.cpp").write_text(dispatch_cpp, encoding="utf-8")

    fp8_cu.unlink()

    setup_src = setup_py.read_text(encoding="utf-8")
    replacement_sources = ", ".join(f'"{rel}"' for rel in generated_sources)
    updated_setup = _replace_exact(
        setup_src,
        '"csrc/fp8_gemm.cu"',
        replacement_sources,
        1,
        "setup.py csrc/fp8_gemm.cu source entry",
    )
    setup_py.write_text(updated_setup, encoding="utf-8")
    return generated_sources


def _render_nvcc_wrapper(real_nvcc: Path) -> str:
    """Render an nvcc wrapper that filters ``-gencode`` flags for split FP8 files."""
    # Use the active interpreter directly; minimal CUDA containers may lack /usr/bin/python3.
    shebang = f"#!{sys.executable}\n"
    return (
        shebang
        + f'''"""Filter -gencode flags per split fp8_gemm_sm<arch> CU file."""

from __future__ import annotations

import os
import re
import sys

REAL_NVCC = {str(real_nvcc)!r}
SPLIT_CU_RE = re.compile(r"^fp8_gemm_sm(89|90|100|120)_.*\\.cu$")
COMPUTE_ARCH_RE = re.compile(r"arch=compute_(\\d+)")
FAMILY_RANGES: dict[str, tuple[int, int]] = {{
    "89": (89, 89),
    "90": (90, 99),
    "100": (100, 119),
    "120": (120, 999),
}}


def _detect_family(args: list[str]) -> str | None:
    for arg in args:
        match = SPLIT_CU_RE.match(os.path.basename(arg))
        if match:
            return match.group(1)
    return None


def _keep_gencode_spec(spec: str, lo: int, hi: int) -> bool:
    match = COMPUTE_ARCH_RE.search(spec)
    if not match:
        return False
    arch_num = int(match.group(1))
    return lo <= arch_num <= hi


def main() -> None:
    args = sys.argv[1:]
    family = _detect_family(args)
    if family is None:
        os.execv(REAL_NVCC, [REAL_NVCC, *args])

    lo, hi = FAMILY_RANGES[family]
    filtered: list[str] = []
    saw_gencode = False
    kept_gencode = 0

    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("-gencode=") or arg.startswith("--generate-code="):
            saw_gencode = True
            spec = arg.split("=", 1)[1]
            if _keep_gencode_spec(spec, lo, hi):
                filtered.append(arg)
                kept_gencode += 1
            i += 1
            continue
        if arg in ("-gencode", "--generate-code") and i + 1 < len(args):
            saw_gencode = True
            spec = args[i + 1]
            if _keep_gencode_spec(spec, lo, hi):
                filtered.extend((arg, spec))
                kept_gencode += 1
            i += 2
            continue
        filtered.append(arg)
        i += 1

    if saw_gencode and kept_gencode == 0:
        sys.stderr.write(
            f"[nvcc-wrap] No -gencode flags matched family sm_{{family}} ({{lo}}..{{hi}}) "
            f"in args: {{args!r}}\\n"
        )
        sys.exit(2)

    os.execv(REAL_NVCC, [REAL_NVCC, *filtered])


if __name__ == "__main__":
    main()
'''
    )


def create_cuda_wrapper(wrap_dir: Path, real_cuda_home: Path) -> Path:
    """Create a symlinked CUDA_HOME directory with a per-file nvcc gencode filter."""
    real_cuda = real_cuda_home.resolve()
    real_bin = real_cuda / "bin"
    real_nvcc = real_bin / "nvcc"
    if not real_nvcc.is_file():
        raise FileNotFoundError(f"Real nvcc not found at {real_nvcc}")
    if wrap_dir.resolve() == real_cuda:
        raise ValueError("Wrapper directory must differ from real CUDA home")

    if wrap_dir.is_symlink():
        wrap_dir.unlink()
    elif wrap_dir.exists():
        shutil.rmtree(wrap_dir)
    wrap_dir.mkdir(parents=True, exist_ok=True)

    for entry in real_cuda.iterdir():
        if entry.name == "bin":
            continue
        (wrap_dir / entry.name).symlink_to(entry)

    wrap_bin = wrap_dir / "bin"
    wrap_bin.mkdir(parents=True, exist_ok=True)
    for entry in real_bin.iterdir():
        if entry.name == "nvcc":
            continue
        (wrap_bin / entry.name).symlink_to(entry)

    wrapper_nvcc = wrap_bin / "nvcc"
    wrapper_nvcc.write_text(_render_nvcc_wrapper(real_nvcc), encoding="utf-8")
    wrapper_nvcc.chmod(0o755)
    return wrapper_nvcc


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for joyomni_ops build preparation."""
    parser = argparse.ArgumentParser(description="Prepare joyomni_ops for low-memory CUDA builds.")
    parser.add_argument("--src", required=True, type=Path, help="Path to copied joyomni_ops dir.")
    parser.add_argument(
        "--cuda-archs",
        default="",
        help="Semicolon-separated CUDA arch list (e.g. '89;90a;100a;120a').",
    )
    parser.add_argument(
        "--cuda-wrap-dir",
        type=Path,
        default=None,
        help="Optional directory to populate with a symlinked CUDA_HOME and nvcc wrapper.",
    )
    parser.add_argument(
        "--real-cuda-home",
        type=Path,
        default=Path("/usr/local/cuda"),
        help="Path to real CUDA toolkit installation.",
    )
    args = parser.parse_args(argv)

    enabled_families = parse_cuda_archs(args.cuda_archs)
    generated = split_fp8_gemm(args.src, enabled_families)
    print(
        f"[prepare_joyomni_ops] Enabled FP8 families: {enabled_families}; "
        f"generated {len(generated)} source files",
        flush=True,
    )

    if args.cuda_wrap_dir is not None:
        wrapper = create_cuda_wrapper(args.cuda_wrap_dir, args.real_cuda_home)
        print(f"[prepare_joyomni_ops] Created nvcc wrapper at {wrapper}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
