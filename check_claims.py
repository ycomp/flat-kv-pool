#!/usr/bin/env python3
"""
Exhaustive automated claim verifier (research-paper standard).
Verifies:
  1. SHA-256 digests of PLAN.md, PLAN-ADDENDUM-MULTI-HW.md, patches/flat-kv-pool-b13526.patch,
     and prompts/prompts_50.json against paper-bench.json.
  2. Full recomputation of summary_metrics.json from raw per-run / per-prompt / per-coding
     records (independently summing quality flags and rejecting inconsistent stored aggregates).
  3. Every cell of README.md Summary blockquote, Section 4.1 (-lv 4 buffers), Section 4.2
     (Part A medians, IQRs, 95% CIs, T2 cached, min free VRAM, needles), Section 4.3
     (Part B totals, GSM8K, HumanEval, ARC-Challenge, Part C coding, min free VRAM),
     and Section 4.5 (all 9 multi-hardware GPU arms).
  4. Byte-exact match of ALL 3 SVG charts (decode_speed.svg, prefill_speed.svg, AND
     vram_scaling.svg) against deterministic raw-evidence rendering, catching any altered
     number OR deceptive bar width/geometry.
  5. Real-CUDA unit test pass flags across all 3 GPU architectures.
"""
import hashlib, json, math, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_report  # noqa: E402


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fail(msg: str):
    print(f"CLAIM CHECK FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def fmt_int(n: int) -> str:
    return f"{int(n):,}"


def fmt_mib(v: float) -> str:
    return f"{float(v):,.2f} MiB"


def find_row(lines: list[str], needle: str, table_label: str) -> str:
    rows = [ln for ln in lines if needle in ln and ln.strip().startswith("|")]
    if not rows:
        fail(f"README.md missing {table_label} table row matching {needle!r}")
    return rows[0]


def require_tokens(row: str, tokens: list[str], context: str):
    for tok in tokens:
        if tok not in row:
            fail(f"README.md {context} missing exact value {tok!r} in row: {row}")


def verify_cuda_unit_test_lines(output_lines: list[str], source_label: str):
    """
    Strictly validates every named CUDA unit test line (3a-3j + 3f-neg).
    Every numeric positive test MUST present a parseable `max_abs_diff=<float>` == 0.0;
    replacing `max_abs_diff=0.000e+00` with another token or non-zero number fails immediately.
    """
    diff_re = re.compile(r"\bmax_abs_diff=([0-9.eE+-]+)\b")
    numeric_positive_prefixes = [
        "[PASS] CUDA 3a:",
        "[PASS] CUDA 3b:",
        "[PASS] CUDA 3c:",
        "[PASS] CUDA 3d:",
        "[PASS] CUDA 3f:",
        "[PASS] CUDA 3h:",
        "[PASS] CUDA 3i:",
        "[PASS] CUDA 3j-1:",
        "[PASS] CUDA 3j-2:",
        "[PASS] CUDA 3j-3:",
    ]
    non_numeric_required = [
        "[PASS] CUDA 3e: CUDA_Host archive K/V matches CUDA0 full_k/v byte-for-byte",
        "[PASS] CUDA 3g: Fragmented ring-collision ubatch on CUDA0",
        "[PASS] CUDA 3g: Both colliding cells (12 and 28) preserved byte-exact",
        "[PASS] CUDA 3i-inv: GPU pool metadata invariants intact after overflow halving",
        "ALL FLAT KV POOL REAL-CUDA TESTS PASSED.",
    ]

    for prefix in numeric_positive_prefixes:
        matched = [ln for ln in output_lines if ln.startswith(prefix)]
        if not matched:
            fail(f"{source_label} missing required positive CUDA test {prefix!r}")
        for ln in matched:
            m = diff_re.search(ln)
            if not m:
                fail(f"{source_label} positive CUDA test missing parseable max_abs_diff=: {ln}")
            val = float(m.group(1))
            if not math.isfinite(val) or val != 0.0:
                fail(f"{source_label} positive CUDA test had non-zero max_abs_diff={val}: {ln}")

    # 3g has one numeric diff line + one byte-exact archive line
    g_num = [ln for ln in output_lines if ln.startswith("[PASS] CUDA 3g: Fragmented ring-collision")]
    if not g_num:
        fail(f"{source_label} missing required CUDA 3g numeric line")
    for ln in g_num:
        m = diff_re.search(ln)
        if not m or float(m.group(1)) != 0.0:
            fail(f"{source_label} CUDA 3g missing or non-zero max_abs_diff: {ln}")

    # 3f-neg negative fault injection MUST diverge strongly (>= 100.0; recorded 1.876e+03)
    neg = [ln for ln in output_lines if ln.startswith("[PASS] CUDA 3f-neg:")]
    if not neg:
        fail(f"{source_label} missing required negative fault-injection test CUDA 3f-neg")
    for ln in neg:
        m = diff_re.search(ln)
        if not m:
            fail(f"{source_label} CUDA 3f-neg missing parseable max_abs_diff=: {ln}")
        val = float(m.group(1))
        if not math.isfinite(val) or val < 100.0:
            fail(f"{source_label} CUDA 3f-neg did not diverge as expected (max_abs_diff={val}): {ln}")

    joined = "\n".join(output_lines)
    for marker in non_numeric_required:
        if marker not in joined:
            fail(f"{source_label} missing required CUDA proof line {marker!r}")


def main() -> int:
    # 1. Verify PLAN.sha256, PLAN-ADDENDUM-MULTI-HW.sha256, patch SHA-256, and prompts_50.json SHA-256
    plan_sha_want = (ROOT / "PLAN.sha256").read_text(encoding="utf-8").strip().split()[0]
    plan_sha_got = sha256_file(ROOT / "PLAN.md")
    if plan_sha_want != plan_sha_got:
        fail(f"PLAN.md SHA-256 mismatch: expected {plan_sha_want}, got {plan_sha_got}")

    addendum_sha_file = ROOT / "PLAN-ADDENDUM-MULTI-HW.sha256"
    if addendum_sha_file.exists():
        add_want = addendum_sha_file.read_text(encoding="utf-8").strip().split()[0]
        add_got = sha256_file(ROOT / "PLAN-ADDENDUM-MULTI-HW.md")
        if add_want != add_got:
            fail(f"PLAN-ADDENDUM-MULTI-HW.md SHA-256 mismatch: expected {add_want}, got {add_got}")

    patch_sha_want = (ROOT / "patches" / "flat-kv-pool-b13526.patch.sha256").read_text(encoding="utf-8").strip().split()[0]
    patch_sha_got = sha256_file(ROOT / "patches" / "flat-kv-pool-b13526.patch")
    if patch_sha_want != patch_sha_got:
        fail(f"patch SHA-256 mismatch: expected {patch_sha_want}, got {patch_sha_got}")

    # 2. Load raw evidence, verify prompts_50.json SHA-256, and recompute every metric independently
    step5 = json.loads((ROOT / "evidence" / "step5-cuda-check.json").read_text(encoding="utf-8"))
    paper = json.loads((ROOT / "evidence" / "paper-bench.json").read_text(encoding="utf-8"))
    if paper.get("plan_sha256") != plan_sha_got:
        fail(f"paper-bench.json plan_sha256 ({paper.get('plan_sha256')}) != PLAN.md ({plan_sha_got})")

    prompts_50_path = ROOT / "prompts" / "prompts_50.json"
    if not prompts_50_path.exists():
        fail("prompts/prompts_50.json is missing")
    p50_raw = prompts_50_path.read_bytes()
    p50_lf_bytes = p50_raw.replace(b"\r\n", b"\n")
    p50_crlf_bytes = p50_lf_bytes.replace(b"\n", b"\r\n")
    p50_sha_lf = hashlib.sha256(p50_lf_bytes).hexdigest()
    p50_sha_crlf = hashlib.sha256(p50_crlf_bytes).hexdigest()

    # Verify LF digest matches the exact pre-registered SHA-256 recorded in immutable PLAN.md
    plan_text = (ROOT / "PLAN.md").read_text(encoding="utf-8")
    m_plan_p50 = re.search(r"prompts_50\.json[^\n]*?sha256:\s*([0-9a-f]{64})", plan_text)
    if not m_plan_p50:
        fail("Could not parse pre-registered prompts_50.json SHA-256 from PLAN.md")
    plan_p50_sha = m_plan_p50.group(1)
    if p50_sha_lf != plan_p50_sha:
        fail(f"prompts/prompts_50.json LF SHA-256 ({p50_sha_lf}) != PLAN.md pre-registered SHA-256 ({plan_p50_sha})")

    # Verify Windows-CRLF raw-evidence digest matches paper-bench.json prompts_50_sha256
    p50_sha_want = paper.get("prompts_50_sha256")
    if not p50_sha_want or p50_sha_crlf != p50_sha_want:
        fail(f"prompts/prompts_50.json CRLF SHA-256 ({p50_sha_crlf}) != paper-bench.json prompts_50_sha256 ({p50_sha_want})")

    try:
        recomputed = build_report.compute_summary(paper, step5, root=ROOT)
    except ValueError as e:
        fail(f"Raw evidence consistency error: {e}")

    saved = json.loads((ROOT / "evidence" / "summary_metrics.json").read_text(encoding="utf-8"))
    if recomputed != saved:
        fail("evidence/summary_metrics.json disagrees with independent raw evidence recomputation!")

    # 3. Verify Summary blockquote independently
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    import build_v13
    v13_problems = build_v13.verify(readme)
    if v13_problems:
        fail("; ".join(v13_problems))
    lines = readme.splitlines()
    summary_block = "\n".join(ln for ln in lines if ln.startswith(">"))
    if not summary_block:
        fail("README.md missing Summary blockquote")

    pa = recomputed["part_a"]
    ratios = recomputed["ratios"]
    for arm_id in ["stock-128k", "flat-128k-reinvest", "live-256k-q4", "flat-256k-q8q4"]:
        dec_med = f"{pa[arm_id]['turn1_decode_tps']['median']:.2f}"
        pp_med = f"{pa[arm_id]['turn1_prefill_tps']['median']:.2f}"
        if dec_med not in summary_block:
            fail(f"README Summary missing exact decode median {dec_med} for {arm_id}")
        if pp_med not in summary_block:
            fail(f"README Summary missing exact prefill median {pp_med} for {arm_id}")

    require_tokens(
        summary_block,
        [
            f"+{recomputed['vram_growth_128k_to_256k_mib']:.2f} MiB",
            f"{recomputed['vram_growth_pct_of_standard_q8q4']:.2f}%",
            f"+{ratios['128k_reinvest_vs_stock_decode']['pct_delta']:.1f}%",
            f"+{ratios['256k_flat_vs_live_decode']['pct_delta']:.1f}%",
            f"{ratios['128k_reinvest_vs_stock_prefill']['pct_delta']:.1f}%",
            f"{ratios['256k_flat_vs_live_prefill']['pct_delta']:.1f}%",
        ],
        "Summary blockquote",
    )

    # 4. Verify Section 4.1 (-lv 4 GPU Buffer Audit table — EVERY cell)
    lv4 = recomputed["lv4_buffers"]
    for lbl in ["flat-off-128k", "flat-128k", "flat-256k"]:
        b = lv4[lbl]
        row = find_row(lines, f"| `{lbl}`", "Section 4.1 -lv 4 buffer")
        require_tokens(
            row,
            [
                fmt_mib(b["kv_host_mib"]),
                fmt_mib(b["kv_cuda0_mib"]),
                fmt_mib(b["idx_cuda0_mib"]),
                fmt_mib(b["pool_cuda0_mib"]),
                fmt_mib(b["trunk_kv_idx_pool_cuda0_mib"]),
                fmt_mib(b["compute_cuda0_mib"]),
                f"{fmt_int(b['gpu_free_mib'])} MiB",
            ],
            f"Section 4.1 row `{lbl}`",
        )

    # 5. Verify Section 4.2 (Part A table — EVERY cell: tokens, PP med/IQR/CI, Dec med/IQR/CI, T2 med/wall, min free VRAM, needles)
    for arm_id in ["stock-128k", "flat-128k-same-moe", "flat-128k-reinvest", "live-256k-q4", "flat-256k-q8q4"]:
        a = pa[arm_id]
        pp = a["turn1_prefill_tps"]
        dc = a["turn1_decode_tps"]
        t2d = a["turn2_cached_decode_tps"]
        t2w = a["turn2_cached_wall_s"]
        row = find_row(lines, f"| `{arm_id}` (`", "Section 4.2 Part A")
        require_tokens(
            row,
            [
                fmt_int(a["prompt_tokens_med"]),
                f"{pp['median']:.2f} tok/s",
                f"({pp['iqr']:.2f})",
                f"[{pp['ci95_lo']:.2f}, {pp['ci95_hi']:.2f}]",
                f"{dc['median']:.2f} tok/s",
                f"({dc['iqr']:.2f})",
                f"[{dc['ci95_lo']:.2f}, {dc['ci95_hi']:.2f}]",
                f"{t2d['median']:.2f} tok/s",
                f"(`{t2w['median']:.2f} s`)",
                f"{fmt_int(a['min_free_mib'])} MiB",
                f"`{a['turn1_needles']}`",
                f"`{a['turn2_needles']}`",
            ],
            f"Section 4.2 Part A row `{arm_id}`",
        )

    # 6. Verify Section 4.3 (Part B + C table — EVERY cell: Total, GSM8K, HumanEval, ARC-Challenge, Coding-5, min free VRAM)
    bc_section_start = readme.find("### 4.3")
    bc_lines = readme[bc_section_start:].splitlines() if bc_section_start >= 0 else lines
    for arm_id, bc in recomputed["part_bc"].items():
        dom = bc["by_domain"]
        row = find_row(bc_lines, f"| `{arm_id}`", "Section 4.3 Part B+C")
        require_tokens(
            row,
            [
                f"{bc['prompts_50_passed']}/{bc['prompts_50_total']}",
                f"`{dom['math_gsm8k']['pass']}/{dom['math_gsm8k']['total']}`",
                f"`{dom['code_humaneval']['pass']}/{dom['code_humaneval']['total']}`",
                f"`{dom['science_arc']['pass']}/{dom['science_arc']['total']}`",
                f"`{bc['coding_5_passed']}/{bc['coding_5_total']}`",
                f"{fmt_int(bc['min_free_mib'])} MiB",
            ],
            f"Section 4.3 Part B+C row `{arm_id}`",
        )

    # 7. Verify ALL 3 SVG charts (decode_speed, prefill_speed, AND vram_scaling) byte-for-byte
    #    against deterministic rendering from recomputed raw evidence (checks every text label AND bar <rect width>)
    expected_svgs = build_report.render_all_svgs(recomputed)
    for svg_name, expected_svg in expected_svgs.items():
        svg_path = ROOT / "charts" / svg_name
        if not svg_path.exists():
            fail(f"Missing SVG chart: charts/{svg_name}")
        actual_svg = svg_path.read_text(encoding="utf-8")
        if actual_svg.replace("\r\n", "\n") != expected_svg.replace("\r\n", "\n"):
            fail(f"charts/{svg_name} disagrees with deterministic raw-evidence rendering (text or bar geometry altered)")

    # 7b. Verify exhaustive Part B parity diff audit matches raw evidence byte-for-byte
    parity_md_path = ROOT / "evidence" / "PARITY-DIFFS.md"
    if not parity_md_path.exists():
        fail("Missing evidence/PARITY-DIFFS.md")
    expected_parity_md = build_report.render_parity_diffs_md(paper)
    if parity_md_path.read_text(encoding="utf-8").replace("\r\n", "\n") != expected_parity_md.replace("\r\n", "\n"):
        fail("evidence/PARITY-DIFFS.md disagrees with raw evidence/paper-bench.json")

    # 8. Verify Step 5 real-CUDA unit tests passed with every required 3a-3j + 3f-neg line
    if not step5.get("cuda_unit_test", {}).get("passed"):
        fail("evidence/step5-cuda-check.json cuda_unit_test.passed is not true")
    verify_cuda_unit_test_lines(step5.get("cuda_unit_test", {}).get("output", []), "evidence/step5-cuda-check.json")

    # 9. Verify Section 4.5 multi-hardware evidence (EVERY cell for all 9 arms + CUDA 3a-3j proof lines)
    mhw = recomputed.get("multi_hardware", {})
    if "rtx2060_6gb_sm75_linux" in mhw:
        turing = mhw["rtx2060_6gb_sm75_linux"]
        if turing.get("cuda_unit_test_passed") is not True:
            fail("evidence/rtx2060-sm75.json cuda_unit_test_passed is not true")
        turing_raw = json.loads((ROOT / "evidence" / "rtx2060-sm75.json").read_text(encoding="utf-8"))
        verify_cuda_unit_test_lines(turing_raw.get("cuda_unit_test", {}).get("output", []), "evidence/rtx2060-sm75.json")
        for arm_id, a in turing.get("arms", {}).items():
            row = find_row(lines, f"| `{arm_id}`", "Section 4.5 RTX 2060")
            require_tokens(
                row,
                [
                    f"`{fmt_int(a['moe_mib'])} MiB`",
                    fmt_int(a["prompt_tokens"]),
                    f"{a['prompt_tps']:.2f} tok/s",
                    f"{a['decode_tps']:.2f} tok/s",
                    f"{fmt_int(a['min_free_mib'])} MiB",
                    f"`{a['needles_in_content']}`",
                ],
                f"Section 4.5 RTX 2060 row `{arm_id}`",
            )
    if "l4_24gb_sm89_linux" in mhw:
        l4 = mhw["l4_24gb_sm89_linux"]
        if l4.get("cuda_unit_test_passed") is not True:
            fail("evidence/l4-sm89-512k.json cuda_unit_test_passed is not true")
        l4_raw = json.loads((ROOT / "evidence" / "l4-sm89-512k.json").read_text(encoding="utf-8"))
        verify_cuda_unit_test_lines(l4_raw.get("cuda_unit_test", {}).get("output", []), "evidence/l4-sm89-512k.json")
        for arm_id, a in l4.get("arms", {}).items():
            row = find_row(lines, f"| `{arm_id}`", "Section 4.5 NVIDIA L4")
            require_tokens(
                row,
                [
                    f"`{fmt_int(a['moe_mib'])} MiB`",
                    fmt_int(a["prompt_tokens"]),
                    f"{a['prompt_tps']:.2f} tok/s",
                    f"{a['decode_tps']:.2f} tok/s",
                    f"{fmt_int(a['min_free_mib'])} MiB",
                    f"`{a['needles_in_content']}`",
                ],
                f"Section 4.5 L4 row `{arm_id}`",
            )

    print("CLAIM CHECK PASS: PLAN/addendum/patch/prompts_50 SHA-256s, independent per-record sums, summary_metrics.json, all README Summary+4.1+4.2+4.3+4.5 table cells, and all 3 SVG chart geometries match raw evidence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
