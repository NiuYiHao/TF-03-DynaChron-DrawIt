"""Locate an aligned PDB and order its C-alpha coordinates by frame and residue."""

from pathlib import Path

import numpy as np

from ..pdb_records import ca_fields, remark_950
from ..utils import PROJECT_ROOT


def find_trajectory(folder="outputs/analysis/trajectories", specified=None, *, trajectory_path=None):
    """Prefer the upstream path to the configured path. Resolve paths from the project root."""
    selected = trajectory_path if trajectory_path is not None else specified
    if selected is not None:
        path = (PROJECT_ROOT / Path(selected).expanduser()).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Expected a trajectory file at {path}")
        return path

    directory = (PROJECT_ROOT / Path(folder).expanduser()).resolve()
    pattern = "*_trajectory.pdb"
    found = sorted({p.resolve() for p in directory.rglob(pattern) if p.is_file()})
    location = directory / "**" / pattern
    if not found:
        raise FileNotFoundError(f"No trajectory found under {location}")
    if len(found) > 1:
        candidates = "\n".join(map(str, found))
        raise ValueError(f"Multiple trajectories under {location}. Specify one:\n{candidates}")
    return found[0]


def read_trajectory(path: str | Path, *, with_residue_names: bool = False):
    """Return sorted frame IDs, xyz in angstroms and residue keys, optionally also names.

    Only the original FRAME_ID identifies a frame. MODEL serials and ATOM order
    need not correspond across files. No alignment or scaling is applied here.
    """
    frames = {}
    names = None
    atoms = None
    fid = None
    with Path(path).open(encoding="ascii") as source:
        for number, line in enumerate(source, 1):
            record = line[:6].strip()
            if record == "MODEL":
                if atoms is not None:
                    raise ValueError(f"Missing ENDMDL before line {number}")
                atoms, fid = {}, None
            elif record == "REMARK":
                remark = remark_950(line)
                if remark is None or remark[0] != "FRAME_ID":
                    continue
                if atoms is None or fid is not None:
                    raise ValueError(f"Unexpected or repeated FRAME_ID at line {number}")
                try:
                    fid = int(remark[1])
                except ValueError as exc:
                    raise ValueError(f"Invalid FRAME_ID at line {number}") from exc
                if fid in frames:
                    raise ValueError(f"Duplicate FRAME_ID {fid} at line {number}")
            elif record == "ATOM" and line[12:16].strip() == "CA" and line[16:17] in (" ", "A"):
                if atoms is None:
                    raise ValueError(f"CA outside MODEL at line {number}")
                try:
                    atom, xyz = ca_fields(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid CA at line {number}: {exc}") from exc
                key = atom[:3]
                if key in atoms:
                    raise ValueError(f"Duplicate CA {key} at line {number}")
                atoms[key] = (atom[3], xyz)
            elif record == "ENDMDL":
                if not atoms or fid is None:
                    raise ValueError(f"Expected MODEL with FRAME_ID and CA records at line {number}")
                current = {key: value[0] for key, value in atoms.items()}
                if names is None:
                    names = current
                    residue_ids = tuple(sorted(names))
                elif names != current:
                    raise ValueError(f"Residue keys or names differ in frame {fid}")
                frames[fid] = [atoms[key][1] for key in residue_ids]
                atoms = None
            elif record == "END":
                if any(rest.strip() for rest in source):
                    raise ValueError("Unexpected records after END")
                break
    if atoms is not None or not frames:
        raise ValueError("Expected complete MODEL / ENDMDL records")
    frame_ids = np.array(sorted(frames), dtype=np.int64)
    coords = np.asarray([frames[i] for i in frame_ids], dtype=np.float64)
    if with_residue_names:
        return frame_ids, coords, residue_ids, tuple(names[key] for key in residue_ids)
    return frame_ids, coords, residue_ids
