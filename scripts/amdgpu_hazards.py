#!/usr/bin/env python3
"""Static hazard verifier for AMDGPU assembly and llvm-objdump disassembly.

Pure Python + stdlib. Reads amdgcn ``.s`` sources or ``llvm-objdump`` text
and reports structured findings (code, severity, line_no, message):

* ``UNDEF``              - unresolved relocations / undefined symbols /
                           placeholder (undecoded) operands.
* ``REGISTER_OOB``       - VGPR/SGPR indices past ``.vgpr_count`` /
                           ``.sgpr_count`` or explicit ``--max-vgpr`` /
                           ``--max-sgpr`` limits.
* ``WMMA_WAR``           - write-after-read or read-after-write overlap
                           between ``v_wmma_*`` instructions with no
                           intervening wait, barrier, nop, branch or label.
* ``DBU_MISSING_WAIT``   - dependent use (read) of a data-buffer load
                           result (ds_read/buffer_load/global_load/...)
                           with no covering ``s_waitcnt``.

Checks are straight-line region-local: labels, branches, barriers, nops and
``s_waitcnt`` close the active hazard window, which keeps false positives on
valid code at zero. Output is deterministically ordered by
``(line_no, code, message)``.

Exit codes: 0 = clean, 1 = findings present, 2 = input/usage error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

# --------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str
    line_no: int
    message: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "code": self.code,
            "severity": self.severity,
            "line_no": self.line_no,
            "message": self.message,
        }


def _sort_key(f: Finding) -> Tuple[int, str, str]:
    return (f.line_no, f.code, f.message)


# --------------------------------------------------------------------------
# Lexing helpers
# --------------------------------------------------------------------------

# Matches v0, v[3], v[0:7], $vgpr12, s[8:11], $sgpr3 ... but never a
# directive name (.vgpr_count), a mnemonic fragment (v_wmma..., s_nop) or a
# special register (scc, vcc, m0, exec) because those lack the digit.
REG_RE = re.compile(
    r"(?<![A-Za-z0-9_$.])\$?([vs])(?:gpr)?\[?(\d+)(?::(\d+))?\]?(?![0-9A-Za-z_])"
)

COMMENT_RE = re.compile(r"(?:;|//).*$")
HEXBYTE_RE = re.compile(r"^(?:[0-9A-Fa-f]{2}:|[0-9A-Fa-f]{2,8})$")  # disasm bytes
ADDR_RE = re.compile(r"^[0-9A-Fa-f]+:$")  # disasm address column
LABEL_RE = re.compile(r"^[A-Za-z_.$][\w.$]*:$")
VGPR_COUNT_RE = re.compile(r"^[ \t]*\.?vgpr_count\s+(\d+)", re.MULTILINE)
SGPR_COUNT_RE = re.compile(r"^[ \t]*\.?sgpr_count\s+(\d+)", re.MULTILINE)
UNDEF_RE = re.compile(r"(UNDEF|<<[A-Za-z_.$][\w.$+ -]*>>|<UNDEF>|\?\?\?)")
WAITCNT_RE = re.compile(r"(lgkmcnt|vmcnt|vlkmcnt|expcnt|xcnt|scnt)\s*\(\s*(\d+)\s*\)")

LOAD_NEEDS: Tuple[Tuple[str, ...], Set[str]] = (
    (("ds_read",), {"lgkmcnt"}),
    (("local_load",), {"lgkmcnt"}),
    (("flat_load",), {"lgkmcnt", "vmcnt"}),
    (("buffer_load",), {"vmcnt"}),
    (("global_load",), {"vmcnt"}),
    (("scratch_load",), {"vmcnt"}),
)
STORE_PREFIXES = (
    "ds_write",
    "ds_writexx",
    "local_store",
    "flat_store",
    "buffer_store",
    "global_store",
    "scratch_store",
)
WMMA_PREFIX = "v_wmma_"
# Dot-notation instruction prefixes seen in some disassembly styles
# (`.v.add.f32`, `.global_load_dword`); anything else starting with '.' is
# an assembler directive and is skipped.
DOT_INST_PREFIXES = (
    "v_",
    "v.",
    "s_",
    "s.",
    "ds_",
    "image_",
    "buffer_",
    "global_",
    "flat_",
    "local_",
    "scratch_",
)
RESET_MNEMONICS = {
    "s_barrier",
    "s_nop",
    "v_nop",
    "s_endpgm",
    "v_endpgm",
    "s_branch",
    "s_setpc",
    "s_delay_ns",
    "s_delay_us",
}
ALL_COUNTERS = {"lgkmcnt", "vmcnt"}


def strip_comment(line: str) -> str:
    return COMMENT_RE.sub("", line).rstrip()


def parse_regs(text: str) -> List[Tuple[str, int, int]]:
    """Return (kind, lo, hi) tuples for every v/s register operand."""
    out: List[Tuple[str, int, int]] = []
    for m in REG_RE.finditer(text):
        lo = int(m.group(2))
        hi = int(m.group(3)) if m.group(3) is not None else lo
        out.append((m.group(1), lo, hi))
    return out


def reg_set(text: str, kind: str = "v") -> Set[int]:
    regs: Set[int] = set()
    for k, lo, hi in parse_regs(text):
        if k == kind:
            regs.update(range(lo, hi + 1))
    return regs


def fmt_regs(regs: Set[int]) -> str:
    if not regs:
        return "no registers"
    ordered = sorted(regs)
    parts: List[str] = []
    start = prev = ordered[0]
    for r in ordered[1:]:
        if r == prev + 1:
            prev = r
            continue
        parts.append(f"v{start}" if start == prev else f"v[{start}:{prev}]")
        start = prev = r
    parts.append(f"v{start}" if start == prev else f"v[{start}:{prev}]")
    return ",".join(parts)


def instruction_text(line: str) -> Optional[str]:
    """Reduce an asm or disasm line to ``mnemonic operand operand`` form.

    Returns None for labels, directives, section headers and blanks.
    """
    text = strip_comment(line).strip()
    if not text or text.startswith("["):
        return None
    if text.startswith("."):
        core = text[1:]
        if not core.startswith(DOT_INST_PREFIXES):
            return None  # assembler directive
        text = core
    if text.startswith("<") and text.endswith(">"):
        return None
    if LABEL_RE.match(text):
        return None
    tokens = text.split()
    i = 0
    while i < len(tokens) and (ADDR_RE.match(tokens[i]) or HEXBYTE_RE.match(tokens[i])):
        i += 1
    if i >= len(tokens):
        return None
    return " ".join(tokens[i:])


def first_operand(insn: str) -> str:
    """Everything after the mnemonic, up to the first comma."""
    parts = insn.split(None, 1)
    if len(parts) < 2:
        return ""
    return parts[1].split(",", 1)[0]


def operand_text(insn: str) -> str:
    parts = insn.split(None, 1)
    return parts[1] if len(parts) > 1 else ""


def operands_after_first(insn: str) -> str:
    """Operand text excluding the first (destination) operand."""
    parts = insn.split(None, 1)
    if len(parts) < 2:
        return ""
    _, _, rest = parts[1].partition(",")
    return rest


def mnemonic_of(insn: str) -> str:
    mn = insn.split(None, 1)[0].lower().rstrip(",;")
    # Dot syntax (s.mov_b32 / v.add.f32) uses '_' for the canonical form.
    return mn.replace(".", "_")


def covered_counters(rest: str) -> Set[str]:
    names = WAITCNT_RE.findall(rest)
    if not names:
        return set(ALL_COUNTERS)
    covered: Set[str] = set()
    for name, _value in names:
        if name == "vlkmcnt":
            covered |= ALL_COUNTERS
        elif name in ALL_COUNTERS:
            covered.add(name)
    return covered


# --------------------------------------------------------------------------
# Analyzer
# --------------------------------------------------------------------------


def _declared_max(text: str, pattern: re.Pattern) -> Optional[int]:
    values = [int(m.group(1)) for m in pattern.finditer(text)]
    return max(values) if values else None


class _PendingLoad:
    __slots__ = ("mnemonic", "line", "needed")

    def __init__(self, mnemonic: str, line: int, needed: Set[str]):
        self.mnemonic = mnemonic
        self.line = line
        self.needed = needed


def analyze_text(
    text: str,
    max_vgpr: Optional[int] = None,
    max_sgpr: Optional[int] = None,
) -> List[Finding]:
    """Static hazard analysis of one assembly/disassembly unit."""
    findings: List[Finding] = []

    vgpr_limit = _declared_max(text, VGPR_COUNT_RE)
    sgpr_limit = _declared_max(text, SGPR_COUNT_RE)
    if vgpr_limit is None:
        vgpr_limit = max_vgpr
    if sgpr_limit is None:
        sgpr_limit = max_sgpr

    loads: Dict[int, _PendingLoad] = {}
    wmma_window: List[Tuple[int, str, Set[int], Set[int]]] = []

    def reset_window() -> None:
        loads.clear()
        wmma_window.clear()

    for line_no, raw in enumerate(text.splitlines(), start=1):
        # -- UNDEF ---------------------------------------------------------
        m = UNDEF_RE.search(strip_comment(raw))
        if m:
            findings.append(
                Finding(
                    "UNDEF",
                    "error",
                    line_no,
                    f"unresolved reference or placeholder operand: {m.group(1)}",
                )
            )

        # -- register bounds (checks every operand, even in directives) ---
        for kind, lo, hi in parse_regs(raw):
            limit = vgpr_limit if kind == "v" else sgpr_limit
            if limit is not None and hi >= limit:
                reg = f"{kind}{lo}" if lo == hi else f"{kind}[{lo}:{hi}]"
                if kind == "v":
                    msg = (
                        f"register {reg} is out of bounds: {hi} >= declared "
                        f"vgpr limit {vgpr_limit} (valid v0-v{vgpr_limit - 1})"
                    )
                else:
                    msg = (
                        f"register {reg} is out of bounds: {hi} >= declared "
                        f"sgpr limit {sgpr_limit} (valid s0-s{sgpr_limit - 1})"
                    )
                findings.append(Finding("REGISTER_OOB", "error", line_no, msg))

        insn = instruction_text(raw)
        if insn is None:
            # A plain label is a merge point: close the hazard window so
            # cross-region pairings are never reported.
            stripped = strip_comment(raw).strip()
            if stripped and LABEL_RE.match(stripped):
                reset_window()
            continue

        mn = mnemonic_of(insn)

        # -- window / waitcnt management ------------------------------------
        if mn.startswith("s_waitcnt"):
            covered = covered_counters(operand_text(insn))
            for reg in [r for r, it in loads.items() if it.needed <= covered]:
                del loads[reg]
            wmma_window.clear()
            continue
        if mn in RESET_MNEMONICS or mn.startswith("s_cbranch"):
            reset_window()
            continue

        src_rest = operands_after_first(insn)

        # -- WMMA hazard window ---------------------------------------------
        if mn.startswith(WMMA_PREFIX):
            writes = reg_set(first_operand(insn), "v")
            reads = reg_set(operands_after_first(insn), "v")
            for prev_no, prev_mn, prev_r, prev_w in wmma_window:
                war = writes & prev_r
                raw_hit = reads & prev_w
                if war:
                    findings.append(
                        Finding(
                            "WMMA_WAR",
                            "warning",
                            line_no,
                            f"{mn} writes {fmt_regs(war)} read by {prev_mn} "
                            f"at line {prev_no} with no intervening "
                            f"wait/barrier/nop (write-after-read)",
                        )
                    )
                elif raw_hit:
                    findings.append(
                        Finding(
                            "WMMA_WAR",
                            "warning",
                            line_no,
                            f"{mn} reads {fmt_regs(raw_hit)} written by "
                            f"{prev_mn} at line {prev_no} with no intervening "
                            f"wait/barrier/nop (read-after-write)",
                        )
                    )
            wmma_window.append((line_no, mn, reads, writes))
            continue

        # -- data-buffer loads ------------------------------------------------
        needed: Optional[Set[str]] = None
        for prefixes, need in LOAD_NEEDS:
            if mn.startswith(prefixes):
                needed = need
                break
        if needed is not None:
            for reg in reg_set(first_operand(insn), "v"):
                loads[reg] = _PendingLoad(mn, line_no, set(needed))
            continue

        # -- dependent use of pending load results ---------------------------
        # First operand is the destination; reads are the remaining operands
        # (a destination that is also read reappears in that list).
        if loads:
            reads = reg_set(src_rest, "v")
            if mn in ("v_readfirstlane", "v_readlane"):
                # These implicitly read EXEC, which depends on every
                # outstanding load result.
                reads |= set(loads)
            for reg in sorted(reads & set(loads)):
                item = loads[reg]
                findings.append(
                    Finding(
                        "DBU_MISSING_WAIT",
                        "warning",
                        line_no,
                        f"{mn} reads v{reg} loaded by {item.mnemonic} at line "
                        f"{item.line} without a covering s_waitcnt "
                        f"({', '.join(sorted(item.needed))})",
                    )
                )
            if mn == "v_readfirstlane":
                for reg in sorted(reads & set(loads)):
                    del loads[reg]

        # -- a write to a pending register retires the stale load -------------
        # Scalar ops never write VGPRs and stores only *read* their data
        # operands (already covered by the dependent-use check above).
        if mn.startswith("s_") or mn.startswith(STORE_PREFIXES):
            writes: Set[int] = set()
        else:
            writes = reg_set(first_operand(insn), "v")
        for reg in writes:
            loads.pop(reg, None)

    # A register tuple can occur twice on one line (dst + acc); identical
    # findings are reported once.
    findings = sorted(set(findings), key=_sort_key)
    return findings


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _read_source(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="amdgpu_hazards.py",
        description="Static AMDGPU assembly hazard verifier (UNDEF, "
        "register bounds, WMMA WAR, missing s_waitcnt).",
    )
    parser.add_argument("files", nargs="*", help="assembly/disassembly files (default: stdin)")
    parser.add_argument("--json", action="store_true", help="emit findings as a JSON array")
    parser.add_argument("--max-vgpr", type=int, default=None, metavar="N",
                        help="VGPR count limit when no .vgpr_count is declared")
    parser.add_argument("--max-sgpr", type=int, default=None, metavar="N",
                        help="SGPR count limit when no .sgpr_count is declared")
    args = parser.parse_args(argv)

    all_findings: List[Finding] = []
    try:
        if args.files:
            for path in args.files:
                all_findings.extend(
                    analyze_text(_read_source(path), args.max_vgpr, args.max_sgpr)
                )
        else:
            all_findings.extend(
                analyze_text(sys.stdin.read(), args.max_vgpr, args.max_sgpr)
            )
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:  # defensive: never crash on malformed input
        print(f"error: malformed input: {exc}", file=sys.stderr)
        return 2

    all_findings.sort(key=_sort_key)
    if args.json:
        json.dump([f.as_dict() for f in all_findings], sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        for f in all_findings:
            print(f"line {f.line_no}: {f.severity} [{f.code}] {f.message}")
        if not all_findings:
            print("no hazards found")
    return 1 if all_findings else 0


if __name__ == "__main__":
    sys.exit(main())
