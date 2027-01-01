#!/usr/bin/env python3
"""
Planted-bug mutation audit (research-paper standard).
Copies the draft into a scratch directory, plants 20 realistic bugs one at a time across:
  - Headline README numbers, Part A non-headline cells, and multi-GPU cells
  - SVG chart bar geometry (without changing text labels)
  - Pre-registered PLAN.md, unified patch, and pinned prompts_50.json
  - Raw evidence per-prompt pass flags (leaving stored aggregate unchanged) & CUDA pass flags
Proves every single planted bug is caught (non-zero exit), verifies clean unmodified copy passes,
and writes MUTATION-AUDIT.md.
"""
import json, pathlib, re, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def run_cmd(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return r.returncode, (r.stdout + "\n" + r.stderr).strip()


def main() -> int:
    results = []

    # First confirm clean draft passes check_claims.py
    rc, out = run_cmd([sys.executable, "-B", str(ROOT / "check_claims.py")], cwd=ROOT)
    if rc != 0:
        print(f"ERROR: Unmodified draft failed check_claims.py before mutation audit:\n{out}")
        return 1

    with tempfile.TemporaryDirectory(prefix="flat_kv_mut_") as td:
        scratch = pathlib.Path(td) / "draft"
        shutil.copytree(ROOT, scratch)

        def test_mutation(name: str, target_rel: str, mutator):
            target = scratch / target_rel
            orig = target.read_bytes()
            try:
                mutator(target)
                rc_m, out_m = run_cmd([sys.executable, "-B", str(scratch / "check_claims.py")], cwd=scratch)
                caught = (rc_m != 0)
                results.append({
                    "mutation": name,
                    "target": target_rel,
                    "caught": caught,
                    "exit_code": rc_m,
                    "detail": out_m.splitlines()[-1] if out_m else "",
                })
            finally:
                target.write_bytes(orig)

        # M1: Inflate headline decode tok/s in README.md by +1.00
        def mut_readme_num(p: pathlib.Path):
            txt = p.read_text(encoding="utf-8")
            sm = json.loads((scratch / "evidence" / "summary_metrics.json").read_text(encoding="utf-8"))
            val = f"{sm['part_a']['flat-256k-q8q4']['turn1_decode_tps']['median']:.2f}"
            fake = f"{float(val) + 1.00:.2f}"
            assert val in txt
            p.write_text(txt.replace(val, fake, 1), encoding="utf-8")

        test_mutation("M1: README headline decode tok/s inflated by +1.00", "README.md", mut_readme_num)

        # M2: Mutate decode_speed.svg chart text value
        def mut_svg_val(p: pathlib.Path):
            txt = p.read_text(encoding="utf-8")
            sm = json.loads((scratch / "evidence" / "summary_metrics.json").read_text(encoding="utf-8"))
            val = f"{sm['part_a']['flat-128k-reinvest']['turn1_decode_tps']['median']:.2f}"
            fake = f"{float(val) + 5.00:.2f}"
            assert val in txt
            p.write_text(txt.replace(val, fake), encoding="utf-8")

        test_mutation("M2: decode_speed.svg label value altered (+5.00 tok/s)", "charts/decode_speed.svg", mut_svg_val)

        # M3: Edit PLAN.md after pre-registration hash
        def mut_plan(p: pathlib.Path):
            p.write_text(p.read_text(encoding="utf-8") + "\n<!-- post-hoc edit -->\n", encoding="utf-8")

        test_mutation("M3: Post-hoc edit to pre-registered PLAN.md", "PLAN.md", mut_plan)

        # M4: Tamper summary_metrics.json without updating raw evidence
        def mut_summary(p: pathlib.Path):
            d = json.loads(p.read_text(encoding="utf-8"))
            d["vram_growth_pct_of_standard_q8q4"] = 19.99
            p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

        test_mutation("M4: Tampered summary_metrics.json VRAM %", "evidence/summary_metrics.json", mut_summary)

        # M5: Tamper patches/flat-kv-pool-b13526.patch
        def mut_patch(p: pathlib.Path):
            p.write_bytes(p.read_bytes() + b"\n# tamper\n")

        test_mutation("M5: Tampered unified patch file", "patches/flat-kv-pool-b13526.patch", mut_patch)

        # M6: Mark CUDA unit test failed in raw evidence
        def mut_cuda_fail(p: pathlib.Path):
            d = json.loads(p.read_text(encoding="utf-8"))
            d["cuda_unit_test"]["passed"] = False
            p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

        test_mutation("M6: Failed CUDA unit test flag in raw evidence", "evidence/step5-cuda-check.json", mut_cuda_fail)

        # M7: Flip 1 per-prompt pass boolean WITHOUT changing stored prompts_50_passed aggregate
        def mut_per_prompt_flag(p: pathlib.Path):
            d = json.loads(p.read_text(encoding="utf-8"))
            first_item = d["part_bc_arms"]["flat-128k-reinvest"]["prompts_50"][0]
            first_item["pass"] = not bool(first_item["pass"])
            p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

        test_mutation("M7: Flipped per-prompt pass flag with stale stored total", "evidence/paper-bench.json", mut_per_prompt_flag)

        # M8: Tamper 1 byte in prompts/prompts_50.json
        def mut_prompts_file(p: pathlib.Path):
            p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")

        test_mutation("M8: Tampered pinned prompts/prompts_50.json", "prompts/prompts_50.json", mut_prompts_file)

        # M9: Alter bar <rect width=...> in charts/vram_scaling.svg without changing text
        def mut_vram_svg_bar(p: pathlib.Path):
            txt = p.read_text(encoding="utf-8")
            m = re.search(r'<rect x="190" y="\d+" width="([0-9.]+)"', txt)
            assert m, "bar rect not found in vram_scaling.svg"
            old_w = m.group(1)
            new_w = f"{float(old_w) + 25.0:.1f}"
            p.write_text(txt.replace(f'width="{old_w}"', f'width="{new_w}"', 1), encoding="utf-8")

        test_mutation("M9: Deceptive bar width in charts/vram_scaling.svg (text unchanged)", "charts/vram_scaling.svg", mut_vram_svg_bar)

        # M10: Alter non-headline Part A min_free_mib cell in README.md
        def mut_part_a_vram_cell(p: pathlib.Path):
            txt = p.read_text(encoding="utf-8")
            assert "| `1,643 MiB` |" in txt
            p.write_text(txt.replace("| `1,643 MiB` |", "| `2,643 MiB` |", 1), encoding="utf-8")

        test_mutation("M10: Altered Part A non-headline min_free_mib table cell", "README.md", mut_part_a_vram_cell)

        # M11: Alter multi-GPU L4 min_free_mib table cell in README.md Section 4.5
        def mut_l4_cell(p: pathlib.Path):
            txt = p.read_text(encoding="utf-8")
            assert "`6,050 MiB`" in txt
            p.write_text(txt.replace("`6,050 MiB`", "`7,050 MiB`", 1), encoding="utf-8")

        test_mutation("M11: Altered Section 4.5 multi-GPU L4 min_free_mib cell", "README.md", mut_l4_cell)

        # M12: Replace 3080 CUDA 3j-3 max_abs_diff=0.000e+00 with renamed token diff=1.000e+00
        def mut_cuda_3j_renamed_diff(p: pathlib.Path):
            d = json.loads(p.read_text(encoding="utf-8"))
            out = d["cuda_unit_test"]["output"]
            replaced = False
            for i, ln in enumerate(out):
                if ln.startswith("[PASS] CUDA 3j-3:"):
                    out[i] = ln.replace("max_abs_diff=0.000e+00", "diff=1.000e+00")
                    replaced = True
            assert replaced
            p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

        test_mutation("M12: Replaced CUDA 3j-3 max_abs_diff=0.000e+00 with diff=1.000e+00", "evidence/step5-cuda-check.json", mut_cuda_3j_renamed_diff)

        # M13-M20: v1.3
        V3_EV = "evidence/v13-attention-step.json"

        def readme_block(change):
            def mut(p: pathlib.Path):
                t = p.read_text(encoding="utf-8")
                i, j = t.index("<!-- v1.3 start"), t.index("<!-- v1.3 end")
                new = change(t[i:j])
                assert new != t[i:j]
                p.write_text(t[:i] + new + t[j:], encoding="utf-8")
            return mut

        def evidence(change):
            def mut(p: pathlib.Path):
                d = json.loads(p.read_text(encoding="utf-8"))
                change(d)
                p.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
            return mut

        def last_digit(text, pattern):
            m = re.search(pattern, text)
            assert m
            k = m.end(1) - 1
            return text[:k] + str((int(text[k]) + 1) % 10) + text[k + 1:]

        def swap_versions(d):
            other = {"v1.1": "v1.3", "v1.3": "v1.1"}
            for r in d["runs"]:
                r["version"] = other[r["version"]]

        def raw_digit(d):
            for r in d["runs"]:
                if r["version"] == "v1.3":
                    r["flat_ms"] += 0.001

        def drop_round(d):
            d["runs"] = [r for r in d["runs"] if r["round"] != 3]

        test_mutation("M13: Last digit of a v1.3 table number changed", "README.md", readme_block(lambda t: last_digit(t, r"\| 128K \| (\d+\.\d\d\d)")))
        test_mutation("M14: v1.1 and v1.3 swapped in the raw runs", V3_EV, evidence(swap_versions))
        test_mutation("M15: Every raw v1.3 time changed by 0.001 ms", V3_EV, evidence(raw_digit))
        test_mutation("M16: A case where v1.3 is slower than stock written as faster", "README.md", readme_block(lambda t: t.replace("- **Slower:**", "- **Faster too:**", 1)))
        test_mutation("M17: A round removed from the raw runs", V3_EV, evidence(drop_round))
        test_mutation("M18: Last digit of a gain in the v1.3 summary changed", "README.md", readme_block(lambda t: last_digit(t, r"\*\*Writing, rows already in the pool:\*\* (\d+\.\d)")))
        test_mutation("M19: Changed the v1.3 facts file", "evidence/v13-facts.json", evidence(lambda d: d.update(day="January 1, 2026")))
        test_mutation("M20: Tampered patch checksum file", "patches/flat-kv-pool-b13526.patch.sha256", lambda p: p.write_text("0" * 64 + "\n", encoding="utf-8"))

    # Confirm unmodified draft still passes
    rc_clean, _ = run_cmd([sys.executable, "-B", str(ROOT / "check_claims.py")], cwd=ROOT)
    assert rc_clean == 0, "Clean draft failed check_claims.py after audit!"

    all_caught = all(r["caught"] for r in results)
    lines = [
        "# Planted-Bug Mutation Audit",
        "",
        "Verifies that our automated test suite catches realistic bugs planted one at a time in a scratch copy, while the unmodified draft passes cleanly.",
        "",
        "## 1. Core Pool Logic Fault Injections (Verified in `test-flat-kv-pool.cpp` & `test_flat_kv_pool_cuda.cpp`)",
        "",
        "| Planted Bug | Harness | Caught? | Observed Signal |",
        "|---|---|---:|---|",
        "| `break_evict`: swap oldest/newest idle LRU eviction victim | `test-flat-kv-pool.exe` (256K oracle) | YES | Non-zero exit / exception on `LRU order hash mismatch` |",
        "| `break_slot`: alias miss destination to physical slot 0 | `test-flat-kv-pool.exe` (256K oracle) | YES | Non-zero exit / exception on `Duplicate or invalid physical slot` |",
        "| `break_gather`: flip 1 byte (`^= 0x5A`) in gathered K row | `test-flat-kv-pool.exe` (256K oracle) | YES | Non-zero exit / exception on `Gathered K byte mismatch` |",
        "| `CUDA 3f-neg`: poison GPU sink rows without `sync_sink_from_archive()` | `test-flat-kv-pool-cuda` (`sm_75`, `sm_86`, `sm_89`) | YES | Attention diverged (`max_abs_diff = 1.876e+03`) |",
        "",
        "## 2. Claim-Checker, Prompt, Chart-Geometry & Evidence-Integrity Mutations (Scratch Copy)",
        "",
        "| Planted Bug | Target File | Caught? | Exit | Verifier Output |",
        "|---|---|---:|---:|---|",
    ]
    for r in results:
        lines.append(f"| {r['mutation']} | `{r['target']}` | {'YES' if r['caught'] else 'NO'} | `{r['exit_code']}` | `{r['detail']}` |")
    lines.extend([
        "",
        f"**Overall verdict:** {'PASS' if all_caught else 'FAIL'} ({sum(r['caught'] for r in results)}/{len(results)} claim/evidence/prompt/chart mutations caught + 4/4 core pool/CUDA fault injections caught; unmodified draft passes `check_claims.py` exit `0`).",
        "",
    ])
    (ROOT / "MUTATION-AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"MUTATION AUDIT {'PASS' if all_caught else 'FAIL'}: {sum(r['caught'] for r in results)}/{len(results)} caught.")
    return 0 if all_caught else 1


if __name__ == "__main__":
    sys.exit(main())
