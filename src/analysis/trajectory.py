"""Resolve optimized NPZ tracks and export aligned, camera-aware PDB files."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from ..pdb_records import ca_fields, remark_950
from .alignment import align_to_reference, initial_rrm1
from .io import read_targets


class RefinedTrack(NamedTuple):
    coords: np.ndarray
    reference: np.ndarray
    residues: tuple
    rotations: np.ndarray
    shifts: np.ndarray
    scores: np.ndarray
    pixel_a: float


def refined_sources(choices, output_dir, *, data_dir=None):
    """Resolve explicit inputs or a single unambiguous NP5 result per method."""
    output_dir = Path(output_dir)
    sources = {}
    for method, choice in choices.items():
        if method not in ("CryoSTAR", "CryoDyna"):
            raise ValueError(f"请使用 CryoSTAR 或 CryoDyna 作为方法名：{method}")
        if choice is None:
            continue
        if choice == "auto":
            stem = method.lower()
            filename = f"{stem}_refined.npz"
            candidates = [output_dir / stem / filename]
            if data_dir is not None:
                candidates.append(Path(data_dir) / filename)
            candidates.extend((output_dir / stem).glob(f"NP5_*/{filename}"))
            found = sorted({p.resolve() for p in candidates if p.is_file()})
            if len(found) > 1:
                raise ValueError(f"找到多组 {method} 结果，请在 REFINED_INPUTS 选一份：{found}")
            if not found:
                continue
            source = found[0]
        else:
            source = Path(choice).expanduser().resolve(strict=True)
            if not source.is_file():
                raise ValueError(f"Expected an NPZ file: {source}")
        if source in sources.values():
            raise ValueError("每种方法应使用各自的优化结果。")
        sources[method] = source
    if not sources:
        raise FileNotFoundError("请运行第 8 节，或在 REFINED_INPUTS 填写已有的逐帧优化结果路径。")
    return sources


def load_refined(source, method, frame_ids):
    source = Path(source)
    fields = ("frame_ids", "coords_A", "frame0_reference_A", "rotations", "shifts_xy_px",
              "cc_after", "pixel_size_A", "chain_ids", "residue_ids", "insertion_codes", "residue_names")
    with np.load(source, allow_pickle=False) as data:
        missing = sorted(set(fields) - set(data.files))
        if missing:
            raise ValueError(f"{source.name} 需要字段 {', '.join(missing)}")
        source_ids = data["frame_ids"]
        if source_ids.ndim != 1 or source_ids.dtype.kind not in "iu":
            raise ValueError("frame_ids 应为一维整数数组。")
        order = np.argsort(source_ids)
        if not np.array_equal(source_ids[order], frame_ids):
            raise ValueError("Optimized frame IDs do not match the target frames.")
        if "settings" in data:
            metadata = json.loads(data["settings"].item())
            label = str(metadata.get("method", method)).lower()
            if method.lower() not in label or metadata.get("training_label") == "rigid_control":
                raise ValueError(f"请核对 {method} 的方法名和实验数据标识：{metadata}")

        numbers = data["residue_ids"]
        chains, codes, names = [np.char.strip(data[k].astype(str))
                                for k in ("chain_ids", "insertion_codes", "residue_names")]
        if numbers.ndim != 1 or numbers.dtype.kind not in "iu" or any(
                a.shape != numbers.shape for a in (chains, codes, names)):
            raise ValueError("请核对 Cα 残基字段的类型和长度。")
        residues = tuple((str(c), int(n), str(i), str(r)) for c, n, i, r in zip(chains, numbers, codes, names))
        if len({r[:3] for r in residues}) != len(residues):
            raise ValueError("同一条链的 Cα 残基编号和插入码应唯一。")
        for chain, number, code, name in residues:
            if not all(field.isascii() and field.isprintable() for field in (chain, code, name)):
                raise ValueError("PDB identifiers must be printable ASCII.")
            if len(chain) > 1 or len(code) > 1 or not 1 <= len(name) <= 3 or not -999 <= number <= 9999:
                raise ValueError(f"请核对 PDB 残基字段：{(chain, number, code, name)}")
        n, m = len(frame_ids), len(residues)
        def array(key, shape):
            value = np.asarray(data[key], dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{source.name} 的 {key} 需要有限值，形状为 {shape}")
            return value
        xyz = array("coords_A", (n, m, 3))[order]
        reference = array("frame0_reference_A", (m, 3))
        rotations = array("rotations", (n, 3, 3))[order]
        shifts = array("shifts_xy_px", (n, 2))[order]
        scores = array("cc_after", (n,))[order]
        pixel_a = float(array("pixel_size_A", ()))
    if pixel_a <= 0 or np.any(np.abs(scores) > 1.00001):
        raise ValueError("请核对像素尺寸和最终 CC 的取值。")
    if not (np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-5, rtol=0)
            and np.allclose(np.linalg.det(rotations), 1, atol=1e-5, rtol=0)):
        raise ValueError("旋转矩阵应正交且行列式为 +1。")
    return RefinedTrack(xyz, reference, residues, rotations, shifts, scores, pixel_a)


def write_trajectory(path, method, frame_ids, track, reference, reference_method):
    if len(frame_ids) > 9999 or len(track.residues) > 99999:
        raise ValueError("模型数或原子数超过 PDB 固定列宽。")
    if len(reference) < 3 or set(initial_rrm1(track)) != set(reference):
        raise ValueError("请核对各方法第 0 帧初始构象的 X 链 RRM1 残基标识。")
    indices = [i for i, key in enumerate(track.residues) if key in reference]
    target_rrm1 = np.stack([reference[track.residues[i]] for i in indices])
    prefix = "REMARK 950 "
    with path.open("w", encoding="ascii", newline="\n") as out:
        def line(s):
            if len(s) > 80:
                raise ValueError(f"PDB 行超出 80 列：{s}")
            out.write(s + "\n")

        line(prefix + f"METHOD {method}")
        line(prefix + f"REFERENCE {reference_method} FRAME 0 INITIAL CA CHAIN X 104-176")
        line(prefix + "CAMERA_A = ALIGNED_A @ CAM_R.T + CAM_T_A (ROW VECTORS)")
        line(prefix + f"PIXEL_A {track.pixel_a:.17g}")
        line(prefix + "PROJECTOR NP5_BILINEAR_DOG_V1")
        line(prefix + "64X64; X RIGHT, Y DOWN; CENTER (31.5,31.5); UNIT CA WEIGHTS")
        line(prefix + "GAUSSIAN 1 PX; DOG 1.2,8 PX; REFLECT; SUPERGAUSSIAN WINDOW 25 PX")
        line(prefix + "MEAN SUBTRACTION AND L2 NORMALIZATION")
        for i, fid in enumerate(frame_ids):
            aligned, q, b = align_to_reference(track.coords[i], indices, target_rrm1)
            camera_r = track.rotations[i] @ q
            shift_a = np.r_[track.shifts[i] * track.pixel_a, 0.0]
            camera_t = shift_a - b @ camera_r.T
            line(f"MODEL     {i + 1:4d}")
            line(prefix + f"FRAME_ID {int(fid)}")
            line(prefix + f"CC_AFTER {track.scores[i]:.15g}")
            for row, values in enumerate(camera_r, 1):
                line(prefix + f"CAM_R{row} " + " ".join(f"{v:.13g}" for v in values))
            line(prefix + "CAM_T_A " + " ".join(f"{v:.13g}" for v in camera_t))
            for serial, (key, coord) in enumerate(zip(track.residues, aligned), 1):
                chain, number, code, name = key
                pos = "".join(f"{v:8.3f}" for v in coord)
                if len(pos) != 24:
                    raise ValueError(f"帧 {fid} 的坐标超出 PDB 的 8.3 列宽。")
                line(f"ATOM  {serial:5d}  CA  {name:>3} {chain:1}{number:4d}{code:1}   "
                     f"{pos}  1.00  0.00           C  ")
            line("ENDMDL")
        line("END")


def read_trajectory(path):
    header, models = {}, []
    meta, ended = None, False
    with Path(path).open(encoding="ascii") as file:
        for line in file:
            if line.startswith("MODEL "):
                if meta is not None or int(line[10:14]) != len(models) + 1:
                    raise ValueError("请核对 PDB 的 MODEL 顺序。")
                meta, atoms, xyz = {}, [], []
            elif line.startswith("REMARK") and (remark := remark_950(line)):
                key, value = remark
                info = header if meta is None else meta
                if key in ("METHOD", "PIXEL_A", "PROJECTOR", "FRAME_ID", "CC_AFTER",
                           "CAM_R1", "CAM_R2", "CAM_R3", "CAM_T_A"):
                    if key in info:
                        raise ValueError(f"PDB 中有重复字段 {key}")
                    info[key] = value
            elif line.startswith("ATOM  "):
                if meta is None or line[12:16].strip() != "CA":
                    raise ValueError("请核对 MODEL 内的 Cα 记录。")
                atom, position = ca_fields(line)
                atoms.append(atom)
                xyz.append(position)
            elif line.startswith("ENDMDL"):
                if meta is None or not atoms:
                    raise ValueError("空的 PDB 模型。")
                def vector(key, meta=meta):
                    values = np.array([float(v) for v in meta[key].split()])
                    if values.shape != (3,) or not np.isfinite(values).all():
                        raise ValueError(f"请核对 PDB 中的 {key}")
                    return values
                required = {"FRAME_ID", "CC_AFTER", "CAM_R1", "CAM_R2", "CAM_R3", "CAM_T_A"}
                if set(meta) != required or not np.isfinite(xyz).all():
                    raise ValueError("Incomplete MODEL metadata or non-finite coordinates.")
                cam_r = np.stack([vector(f"CAM_R{row}") for row in (1, 2, 3)])
                if not (np.allclose(cam_r @ cam_r.T, np.eye(3), rtol=0, atol=1.01e-5)
                        and np.isclose(np.linalg.det(cam_r), 1., rtol=0, atol=1.01e-5)):
                    raise ValueError("Invalid camera rotation.")
                models.append((int(meta["FRAME_ID"]), tuple(atoms), np.array(xyz), cam_r,
                               vector("CAM_T_A"), float(meta["CC_AFTER"])))
                meta = None
            elif line.rstrip() == "END":
                ended = True
                if any(rest.strip() for rest in file):
                    raise ValueError("Unexpected records after END.")
                break
    if not ended or meta is not None or not models or header.get("PROJECTOR") != "NP5_BILINEAR_DOG_V1":
        raise ValueError("请核对 PDB 模型边界和投影参数版本。")
    if not {"METHOD", "PIXEL_A"} <= header.keys():
        raise ValueError("Missing trajectory method or pixel size.")
    return header, models


def _destination(method, source, images, reference, reference_method, export_dir):
    stem = method.lower()
    digest = hashlib.sha256(b"NP5-trajectory-v1")
    digest.update(source.read_bytes())
    digest.update(np.ascontiguousarray(images).view(np.uint8))
    digest.update(reference_method.encode("ascii"))
    for key in sorted(reference):
        digest.update(str(key).encode("ascii"))
        digest.update(np.ascontiguousarray(reference[key]).view(np.uint8))
    destination = export_dir / f"{stem}_{digest.hexdigest()[:12]}"
    return destination / f"{stem}_trajectory.pdb"


def export_trajectories(choices, output_dir, *, target_path=None, data_dir=None):
    """Audit against supplied targets, or export only the PDB for NP5 frames 0..149."""
    if target_path is None:
        frame_ids, images = np.arange(150), np.empty(0)
    else:
        frame_ids, images = read_targets(target_path)
    sources = refined_sources(choices, output_dir, data_dir=data_dir)
    tracks = {method: load_refined(path, method, frame_ids) for method, path in sources.items()}
    reference_method = "CryoSTAR" if "CryoSTAR" in tracks else "CryoDyna"
    reference = initial_rrm1(tracks[reference_method])
    export_dir = Path(output_dir) / "trajectories"
    paths = {method: _destination(method, source, images, reference, reference_method, export_dir)
             for method, source in sources.items()}
    export_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=export_dir) as tmp:
        for method, path in paths.items():
            stage = Path(tmp) / path.parent.name
            stage.mkdir()
            write_trajectory(stage / path.name, method, frame_ids, tracks[method],
                             reference, reference_method)
            if target_path is not None:
                from .validation import audit_trajectory

                audit_trajectory(stage / path.name, method, tracks[method], frame_ids, images)
        # No destination is changed until every method has passed.
        for path in paths.values():
            stage = Path(tmp) / path.parent.name
            if not path.parent.exists():
                stage.rename(path.parent)
                continue
            for item in stage.rglob("*"):
                if item.is_file():
                    dest = path.parent / item.relative_to(stage)
                    dest.parent.mkdir(exist_ok=True)
                    item.replace(dest)
    return paths
