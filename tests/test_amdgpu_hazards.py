"""Tests for the static AMDGPU hazard verifier (scripts/amdgpu_hazards.py)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "amdgpu_hazards.py"
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import amdgpu_hazards  # noqa: E402


def codes_on(text, line=None, **kw):
    findings = amdgpu_hazards.analyze_text(text, **kw)
    if line is not None:
        findings = [f for f in findings if f.line_no == line]
    return [(f.code, f.severity, f.line_no) for f in findings]


# A valid kernel: metadata-consistent register use, every load covered by a
# matching s_waitcnt, every dependent v_wmma_* pair separated by a
# wait/barrier/nop/branch, no unresolved references.
CLEAN_ASM = """\
	.amdgpu_target gfx908
	.globl	k_clean
	.text
k_clean:
	.amdhsa_kernel k_clean
		.me 1
		.vgpr_count 64
		.sgpr_count 40
	.end_amdhsa_kernel
	mov.u32 s33, s2
	global_load_dword v1, off, s[8:11]
	s_waitcnt vmcnt(0)
	v_add_u32_e32 v2, v1, v0
	ds_read_b32 v5, s[6:7]
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v6, v5, v4
	buffer_store_dword v6, s33, s[8:15], 0 offen
loop:
	v_wmma_accd_f32_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]
	s_waitcnt vmcnt(0)
	v_wmma_accd_f32_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]
	s_barrier
	v_wmma_accd_f32_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]
	v_nop
	v_wmma_accd_f32_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]
	s_branch loop
"""

CLEAN_DISASM = """\
/home/build/kernels.llvm.obj:	file format elf64-amdgpu

Disassembly of section .text.k_dirty:

0000000000000000 <k_dirty>:
       0:	bf 82 00 00 00 00 00 81 \ts_mov_b32 s2, -1
       8:	e8 ff ff ff ff ff ff ff \tglobal_load_dwordx2 v[0:1], off, s[0:3]
      10:	04 00 80 7f 00 00 00 be \ts_waitcnt vmcnt(0)
      18:	d1 06 00 00 08 00 10 00 \tv_wmma_f32_16x16x16_f16 v[0:7], v[0:7], v[8:15], v[16:23]
      20:	01 23 45 67 89 ab cd ef \ts_nop 0
      28:	d1 06 00 00 08 00 10 00 \tv_wmma_f32_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]
      30:	f8 ff ff ff ff ff ff ff \ts_endpgm
"""


class CleanSnippetsProduceNoFindings(unittest.TestCase):
    def test_clean_asm_kernel(self):
        self.assertEqual(amdgpu_hazards.analyze_text(CLEAN_ASM), [])

    def test_clean_llvm_objdump_output(self):
        self.assertEqual(amdgpu_hazards.analyze_text(CLEAN_DISASM), [])

    def test_empty_input_is_clean(self):
        self.assertEqual(amdgpu_hazards.analyze_text(""), [])
        self.assertEqual(amdgpu_hazards.analyze_text("\n\n   \n\t\n"), [])

    def test_special_registers_never_flagged(self):
        text = (
            "\t.vgpr_count 4\n\t.sgpr_count 8\n"
            "\ts_mov_b32 m0, -1\n"
            "\ts_cmp_eq_u32 vcc, 0, s2\n"
            "\ts_cbranch_scc1 target\n"
            "\tv_mov_b32_b64 exec, -1\n"
            "\ts_movk_i32 scc, 0x1f\n"
            "target:\n"
            "\ts_endpgm\n"
        )
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])


class UndefDetection(unittest.TestCase):
    def test_unresolved_relocation_symbol(self):
        text = "\tglobal_load_dword v0, off, <<kern_addr>>\n"
        self.assertEqual(codes_on(text, 1), [("UNDEF", "error", 1)])

    def test_undef_placeholder_operand(self):
        text = "\tv_add_f32_e32 v1, UNDEF, v0\n"
        self.assertEqual(codes_on(text, 1), [("UNDEF", "error", 1)])

    def test_undecoded_instruction(self):
        text = "    50:\t00 00 00 00 \t???\n"
        self.assertEqual(codes_on(text, 1), [("UNDEF", "error", 1)])

    def test_undef_line_numbers(self):
        text = (
            "\t.amdgpu_target gfx908\n"  # 1
            "\t// no problem here\n"  # 2
            "\tv_mov_b32 v0, <UNDEF>\n"  # 3
            "\tv_mov_b32 v1, s2\n"  # 4
            "\tbuffer_load_dword v2, s4, s[8:15], <<bias>>\n"  # 5
        )
        self.assertEqual(
            codes_on(text), [("UNDEF", "error", 3), ("UNDEF", "error", 5)]
        )


class RegisterBounds(unittest.TestCase):
    def test_vgpr_out_of_bounds(self):
        text = "\t.vgpr_count 8\n\t.global_load_dword v20, off, s[4:5]\n"
        findings = amdgpu_hazards.analyze_text(text)
        self.assertEqual([(f.code, f.line_no) for f in findings], [("REGISTER_OOB", 2)])
        self.assertIn("v20", findings[0].message)

    def test_sgpr_out_of_bounds(self):
        text = "\t.sgpr_count 16\n\ts_mov_b32 s3, s20\n"
        findings = amdgpu_hazards.analyze_text(text)
        self.assertEqual([(f.code, f.line_no) for f in findings], [("REGISTER_OOB", 2)])
        self.assertIn("s20", findings[0].message)

    def test_register_tuple_high_element_checked(self):
        text = "\t.vgpr_count 8\n\tv_wmma_f16_16x16x16_f16 v[4:11], v[0:3], v[0:3], v[4:11]\n"
        findings = amdgpu_hazards.analyze_text(text)
        self.assertEqual([f.line_no for f in findings], [2])
        self.assertIn("v[4:11]", findings[0].message)

    def test_in_bounds_tuple_is_clean(self):
        text = "\t.vgpr_count 24\n\tv_wmma_f16_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]\n"
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_no_bounds_check_without_declaration(self):
        text = "\tv_add_f32_e32 v250, v1, v2\n"
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_explicit_cli_style_limits_apply_when_undeclared(self):
        text = "\tv_add_f32_e32 v12, v1, v2\n\ts_mov_b32 s3, s30\n"
        findings = amdgpu_hazards.analyze_text(text, max_vgpr=8, max_sgpr=24)
        self.assertEqual([f.line_no for f in findings], [1, 2])

    def test_declared_count_wins_over_cli_limit(self):
        text = "\t.vgpr_count 32\n\tv_add_f32_e32 v20, v1, v2\n"
        self.assertEqual(amdgpu_hazards.analyze_text(text, max_vgpr=8), [])


class WmmaHazards(unittest.TestCase):
    WMMA_A = "\tv_wmma_f16_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]\n"
    WMMA_B = "\tv_wmma_f16_16x16x16_f16 v[8:15], v[16:23], v[24:31], v[8:15]\n"

    def test_write_after_read_pair(self):
        findings = amdgpu_hazards.analyze_text(self.WMMA_A + self.WMMA_B)
        self.assertEqual([(f.code, f.line_no) for f in findings], [("WMMA_WAR", 2)])
        self.assertIn("write-after-read", findings[0].message)
        self.assertIn("line 1", findings[0].message)

    def test_read_after_write_accumulator(self):
        # Same accumulator written then read with no barrier in between.
        findings = amdgpu_hazards.analyze_text(self.WMMA_A + self.WMMA_A)
        self.assertEqual([f.code for f in findings], ["WMMA_WAR"])
        self.assertEqual(findings[0].line_no, 2)

    def test_waitcnt_between_pair_is_clean(self):
        text = self.WMMA_A + "\ts_waitcnt vmcnt(0)\n" + self.WMMA_B
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_barrier_between_pair_is_clean(self):
        text = self.WMMA_A + "\ts_barrier\n" + self.WMMA_B
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_nop_between_pair_is_clean(self):
        text = self.WMMA_A + "\tv_nop\n" + self.WMMA_B
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_branch_region_break_is_clean(self):
        text = self.WMMA_A + "\ts_branch tail\ntail:\n" + self.WMMA_B
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_non_overlapping_pair_is_clean(self):
        b = "\tv_wmma_f16_16x16x16_f16 v[32:39], v[40:47], v[48:55], v[32:39]\n"
        self.assertEqual(amdgpu_hazards.analyze_text(self.WMMA_A + b), [])

    def test_dot_notation_is_recognized(self):
        a = "\t.v.wmma_f16_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]\n"
        b = "\t.v.wmma_f16_16x16x16_f16 v[8:15], v[16:23], v[24:31], v[8:15]\n"
        self.assertEqual(
            [f.code for f in amdgpu_hazards.analyze_text(a + b)], ["WMMA_WAR"]
        )


class DataBufferHazards(unittest.TestCase):
    def test_ds_read_used_without_lgkmcnt_wait(self):
        text = "\tds_read_b32 v5, s[6:7]\n\tv_add_f32_e32 v6, v5, v4\n"
        findings = amdgpu_hazards.analyze_text(text)
        self.assertEqual([(f.code, f.line_no) for f in findings], [("DBU_MISSING_WAIT", 2)])
        self.assertIn("lgkmcnt", findings[0].message)
        self.assertIn("line 1", findings[0].message)

    def test_ds_read_with_lgkmcnt_wait_is_clean(self):
        text = (
            "\tds_read_b32 v5, s[6:7]\n"
            "\ts_waitcnt lgkmcnt(0)\n"
            "\tv_add_f32_e32 v6, v5, v4\n"
        )
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_global_load_used_without_vmcnt_wait(self):
        text = "\tglobal_load_dword v1, off, s[8:11]\n\tv_accpt v2, v1\n"
        self.assertEqual(
            [f.code for f in amdgpu_hazards.analyze_text(text)], ["DBU_MISSING_WAIT"]
        )

    def test_wrong_waitcnt_counter_does_not_release_load(self):
        text = (
            "\tglobal_load_dword v1, off, s[8:11]\n"
            "\ts_waitcnt lgkmcnt(0)\n"
            "\tv_accpt v2, v1\n"
        )
        self.assertEqual(
            [f.code for f in amdgpu_hazards.analyze_text(text)], ["DBU_MISSING_WAIT"]
        )

    def test_vmcnt_wait_clears_vector_loads(self):
        text = (
            "\tglobal_load_dword v1, off, s[8:11]\n"
            "\ts_waitcnt vmcnt(0)\n"
            "\tv_accpt v2, v1\n"
        )
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_write_over_pending_load_retires_it(self):
        text = (
            "\tglobal_load_dword v1, off, s[8:11]\n"
            "\tv_mov_b32 v1, s2\n"
            "\tv_add_u32_e32 v2, v1, v0\n"
        )
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_branch_region_break_is_clean(self):
        text = (
            "\tds_read_b32 v5, s[6:7]\n"
            "\ts_branch skip\n"
            "skip:\n"
            "\tv_add_f32_e32 v6, v5, v4\n"
        )
        self.assertEqual(amdgpu_hazards.analyze_text(text), [])

    def test_load_tuple_destination_all_pending(self):
        text = (
            "\tds_read_b32 v[3:4], s[6:7]\n"
            "\tv_add_f32_e32 v6, v4, v2\n"
        )
        findings = amdgpu_hazards.analyze_text(text)
        self.assertEqual([f.code for f in findings], ["DBU_MISSING_WAIT"])
        self.assertIn("v4", findings[0].message)


class OrderingAndStructure(unittest.TestCase):
    def test_findings_sorted_and_shaped(self):
        text = (
            "\t.vgpr_count 8\n"  # 1
            "\tv_add_f32_e32 v20, v1, v2\n"  # 2  REGISTER_OOB
            "\tds_read_b32 v5, s[6:7]\n"  # 3
            "\tv_add_f32_e32 v6, UNDEF, v5\n"  # 4  UNDEF + DBU
        )
        findings = amdgpu_hazards.analyze_text(text)
        keys = [(f.line_no, f.code) for f in findings]
        self.assertEqual(
            keys,
            [(2, "REGISTER_OOB"), (4, "DBU_MISSING_WAIT"), (4, "UNDEF")],
        )
        for f in findings:
            d = f.as_dict()
            self.assertEqual(
                sorted(d), ["code", "line_no", "message", "severity"]
            )
            self.assertIsInstance(d["message"], str)
            self.assertIn(d["severity"], ("error", "warning"))


class CommandLineInterface(unittest.TestCase):
    def run_cli(self, args, input_text=None):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            input=input_text,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def write_temp(self, text):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".s", delete=False, encoding="utf-8"
        )
        handle.write(text)
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return handle.name

    def test_clean_file_exits_zero(self):
        path = self.write_temp(CLEAN_ASM)
        proc = self.run_cli([path])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("no hazards found", proc.stdout)

    def test_findings_exit_nonzero_and_print_lines(self):
        path = self.write_temp("\tv_add_f32_e32 v1, UNDEF, v0\n")
        proc = self.run_cli([path])
        self.assertEqual(proc.returncode, 1)
        self.assertIn("UNDEF", proc.stdout)

    def test_json_output_structure(self):
        path = self.write_temp("\t.vgpr_count 4\n\tv_add_f32_e32 v20, v1, v2\n")
        proc = self.run_cli(["--json", path])
        self.assertEqual(proc.returncode, 1)
        payload = json.loads(proc.stdout)
        self.assertEqual(len(payload), 1)
        self.assertEqual(
            sorted(payload[0]), ["code", "line_no", "message", "severity"]
        )
        self.assertEqual(payload[0]["code"], "REGISTER_OOB")
        self.assertEqual(payload[0]["line_no"], 2)

    def test_stdin_mode(self):
        proc = self.run_cli([], input_text=CLEAN_ASM)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = self.run_cli([], input_text="\ts_mov_b32 s9, UNDEF\n")
        self.assertEqual(proc.returncode, 1)

    def test_empty_stdin_exits_zero(self):
        proc = self.run_cli([], input_text="")
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_missing_file_exits_two(self):
        proc = self.run_cli([str(REPO_ROOT / "no_such_kernel_file.s")])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("error", proc.stderr)

    def test_garbage_input_does_not_crash(self):
        path = self.write_temp("]]]] {{{ \x00\x01\x02 v[ ]]] not asm at all 42,,\n" * 5)
        proc = self.run_cli([path])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
