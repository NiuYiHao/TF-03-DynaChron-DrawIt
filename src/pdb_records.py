"""PDB record fields shared by trajectory auditing and figure input."""

from math import isfinite


def remark_950(line: str) -> tuple[str, str] | None:
    fields = line.split(maxsplit=3)
    if len(fields) < 3 or fields[:2] != ["REMARK", "950"]:
        return None
    return fields[2], fields[3].strip() if len(fields) == 4 else ""


def ca_fields(line: str):
    """Read a selected C-alpha record, preserving insertion code and residue name."""
    if len(line.rstrip("\r\n")) < 54 or not line[17:20].strip():
        raise ValueError("Incomplete CA record.")
    atom = (line[21].strip(), int(line[22:26]), line[26].strip(), line[17:20].strip())
    xyz = [float(line[k:k + 8]) for k in (30, 38, 46)]
    if not all(map(isfinite, xyz)):
        raise ValueError("CA coordinates must be finite.")
    return atom, xyz
