"""Lexicographic linear constraint solver, rank-based DOF analyzer, conflict explainer, and area calibrator.

Solves `DatumModel` variables `u = [axis_positions..., class_thicknesses...]` in strict priority tiers:
- **Tier 1 (Hard):** Pinned axes, locked thickness classes, and `priority="hard"` constraints.
  Solved via SVD to obtain exact minimum-perturbation solution `u1`, exact mathematical rank,
  per-variable DOF status, orthonormal nullspace basis `Z1`, and minimal conflicting sets (`explain_conflict`).
- **Tier 2 (Soft):** `priority="soft"` constraints solved strictly inside `Z1` (zero violation of Tier 1),
  producing remaining nullspace `Z2`.
- **Tier 3 (Image evidence):** Axis `evidence_px` anchors and measured thickness priors solved strictly
  inside `Z2` (so noisy pixels never pull dimensioned walls off exact mm values).
- **Reference (Driven):** `priority="reference"` constraints are never enforced; only checked against
  their `rounding_tol_mm`.
"""

from __future__ import annotations

import math
import time

import numpy as np
from shapely.geometry import Point, Polygon

from scan2cad.cad.datum import (
    ConflictSet,
    DatumConstraint,
    DatumModel,
    FaceRef,
    Provenance,
    SolveCache,
)


# --- Variable indexing & linear row construction --------------------------------------------------


def _build_var_map(model: DatumModel) -> tuple[dict[tuple[str, str], int], np.ndarray, list[str], list[str]]:
    ax_ids = list(model.axes.keys())
    tc_ids = list(model.thickness_classes.keys())
    vmap: dict[tuple[str, str], int] = {}
    u0 = np.zeros(len(ax_ids) + len(tc_ids), dtype=float)
    for i, aid in enumerate(ax_ids):
        vmap[("axis", aid)] = i
        u0[i] = model.axes[aid].pos_mm
    off = len(ax_ids)
    for j, tid in enumerate(tc_ids):
        vmap[("thickness", tid)] = off + j
        u0[off + j] = model.thickness_classes[tid].thickness_mm
    return vmap, u0, ax_ids, tc_ids


def _ref_coeffs(model: DatumModel, vmap: dict[tuple[str, str], int], ref: FaceRef) -> dict[int, float] | None:
    if ref.kind == "axis":
        key = ("axis", ref.target_id)
        if key not in vmap:
            return None
        return {vmap[key]: 1.0}
    if ref.kind == "wall_face":
        if ref.target_id not in model.walls:
            return None
        w = model.walls[ref.target_id]
        ka = ("axis", w.axis_id)
        kt = ("thickness", w.thickness_class_id)
        if ka not in vmap or kt not in vmap:
            return None
        out = {vmap[ka]: 1.0}
        c = w.face_coeff(ref.face)
        if abs(c) > 1e-12:
            out[vmap[kt]] = c
        return out
    return None


def _eval_ref(coeffs: dict[int, float], u: np.ndarray) -> float:
    return sum(v * float(u[i]) for i, v in coeffs.items())


def _constraint_rows(
    model: DatumModel,
    vmap: dict[tuple[str, str], int],
    u0: np.ndarray,
    c: DatumConstraint,
) -> list[tuple[np.ndarray, float, float]]:
    """Expand a `DatumConstraint` into linear rows `(row_vec, rhs_mm, weight)`."""
    n = len(u0)
    rows: list[tuple[np.ndarray, float, float]] = []
    if c.kind == "thickness":
        if not c.stops or not c.values_mm:
            return []
        st = c.stops[0]
        tid = st.target_id
        if st.kind == "wall_face" and st.target_id in model.walls:
            tid = model.walls[st.target_id].thickness_class_id
        key = ("thickness", tid)
        if key not in vmap:
            return []
        r = np.zeros(n, dtype=float)
        r[vmap[key]] = 1.0
        rows.append((r, float(c.values_mm[0]), c.weight))
        return rows

    if c.kind == "equal_spacing" and len(c.stops) == 3:
        c0 = _ref_coeffs(model, vmap, c.stops[0])
        c1 = _ref_coeffs(model, vmap, c.stops[1])
        c2 = _ref_coeffs(model, vmap, c.stops[2])
        if c0 is None or c1 is None or c2 is None:
            return []
        r = np.zeros(n, dtype=float)
        for i, v in c0.items():
            r[i] += v
        for i, v in c1.items():
            r[i] -= 2.0 * v
        for i, v in c2.items():
            r[i] += v
        rows.append((r, 0.0, c.weight))
        return rows

    if c.kind in ("distance", "dim_chain") and len(c.stops) >= 2 and len(c.values_mm) >= len(c.stops) - 1:
        for j in range(len(c.stops) - 1):
            ca = _ref_coeffs(model, vmap, c.stops[j])
            cb = _ref_coeffs(model, vmap, c.stops[j + 1])
            if ca is None or cb is None:
                continue
            target = float(c.values_mm[j])
            va, vb = _eval_ref(ca, u0), _eval_ref(cb, u0)
            # Preserve geometric ordering when target > 0 (or sign of target when target == 0).
            sign = 1.0 if (target == 0.0 or vb >= va - 1e-6) else -1.0
            r = np.zeros(n, dtype=float)
            for i, v in cb.items():
                r[i] += sign * v
            for i, v in ca.items():
                r[i] -= sign * v
            if np.linalg.norm(r) > 1e-12:
                rows.append((r, target, c.weight))
        return rows

    return rows


# --- SVD nullspace & minimal conflict finder ------------------------------------------------------


def _svd_solve_and_nullspace(
    A: np.ndarray,
    b: np.ndarray,
    u0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Solve `A u = b` with minimum-norm shift from `u0` via SVD.

    Returns `(u_sol, Z_nullspace, rank, residual_vec)`.
    """
    n = len(u0)
    if A.size == 0 or A.shape[0] == 0:
        return u0.copy(), np.eye(n, dtype=float), 0, np.zeros(0, dtype=float)
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    tol = max(1e-8, 1e-9 * (float(s[0]) if len(s) else 1.0) * max(A.shape))
    rank = int(np.sum(s > tol))
    rhs = b - A @ u0
    if rank > 0:
        du = Vt[:rank].T @ ((U[:, :rank].T @ rhs) / s[:rank])
    else:
        du = np.zeros(n, dtype=float)
    u_sol = u0 + du
    Z = Vt[rank:].T if rank < n else np.zeros((n, 0), dtype=float)
    res = A @ u_sol - b
    return u_sol, Z, rank, res


def _check_feasible(rows_by_id: dict[str, list[tuple[np.ndarray, float]]], keep_ids: list[str], u0: np.ndarray, tol: float) -> float:
    mat_rows, rhs = [], []
    for cid in keep_ids:
        for r, b in rows_by_id.get(cid, []):
            mat_rows.append(r)
            rhs.append(b)
    if not mat_rows:
        return 0.0
    A = np.vstack(mat_rows)
    b = np.asarray(rhs, dtype=float)
    _, _, _, res = _svd_solve_and_nullspace(A, b, u0)
    return float(np.max(np.abs(res))) if res.size else 0.0


def explain_conflicts(
    model: DatumModel,
    hard_rows_by_id: dict[str, list[tuple[np.ndarray, float]]],
    fixed_rows: list[tuple[np.ndarray, float]],
    u0: np.ndarray,
    tol_mm: float = 0.5,
) -> list[ConflictSet]:
    """Find minimal conflicting subset(s) (MUS) of hard constraints + recommend which one to demote."""
    all_ids = list(hard_rows_by_id.keys())
    if not all_ids:
        return []
    combined: dict[str, list[tuple[np.ndarray, float]]] = {"__fixed__": fixed_rows}
    combined.update(hard_rows_by_id)
    base_keys = ["__fixed__"] + all_ids
    base_err = _check_feasible(combined, base_keys, u0, tol_mm)
    if base_err <= tol_mm:
        return []

    # Deletion-based MUS over hard constraint IDs (fast for typical <= 50 constraints).
    mus = list(all_ids)
    for cid in list(all_ids):
        trial = ["__fixed__"] + [k for k in mus if k != cid]
        if _check_feasible(combined, trial, u0, tol_mm) > tol_mm:
            mus.remove(cid)
    mus_err = _check_feasible(combined, ["__fixed__"] + mus, u0, tol_mm)

    # Suggest dropping the constraint with lowest provenance confidence (tie-break: largest rounding_tol, then last).
    def _drop_priority(cid: str) -> tuple[float, float]:
        c = model.constraints.get(cid)
        if c is None:
            return (1.0, 0.0)
        return (c.provenance.confidence, -c.rounding_tol_mm)

    suggested = min(mus, key=_drop_priority) if mus else None
    msg = (
        f"Hard constraints {mus} are mutually inconsistent (residual {mus_err:.1f} mm). "
        f"Consider demoting '{suggested}' to priority='reference' or relaxing its target."
    )
    return [ConflictSet(constraint_ids=mus, max_residual_mm=round(mus_err, 2), suggested_drop_id=suggested, message=msg)]


# --- Main lexicographic linear solver -------------------------------------------------------------


def solve_datum(model: DatumModel, hard_tol_mm: float = 0.5) -> SolveCache:
    """Solve `model` in-place via 3-tier lexicographic linear projection; populate & return `model.solve_cache`."""
    t0 = time.perf_counter()
    vmap, u0, ax_ids, tc_ids = _build_var_map(model)
    n = len(u0)
    if n == 0:
        sc = SolveCache(converged=True, solve_ms=0.0)
        model.solve_cache = sc
        return sc

    # --- Tier 1: Pinned axes, locked thickness classes, and hard constraints ---
    fixed_rows: list[tuple[np.ndarray, float]] = []
    for aid in ax_ids:
        ax = model.axes[aid]
        if ax.pinned:
            r = np.zeros(n, dtype=float)
            r[vmap[("axis", aid)]] = 1.0
            fixed_rows.append((r, ax.pos_mm))
    for tid in tc_ids:
        tc = model.thickness_classes[tid]
        if tc.locked:
            r = np.zeros(n, dtype=float)
            r[vmap[("thickness", tid)]] = 1.0
            fixed_rows.append((r, tc.thickness_mm))

    hard_rows_by_id: dict[str, list[tuple[np.ndarray, float]]] = {}
    soft_rows: list[tuple[np.ndarray, float, float, str]] = []
    ref_rows: list[tuple[np.ndarray, float, str, float]] = []

    for cid, c in model.constraints.items():
        expanded = _constraint_rows(model, vmap, u0, c)
        if not expanded:
            continue
        if c.priority == "hard":
            hard_rows_by_id[cid] = [(r, b) for r, b, _ in expanded]
        elif c.priority == "soft":
            for r, b, w in expanded:
                soft_rows.append((r, b, w, cid))
        else:  # "reference" (driven, checked only)
            for r, b, _ in expanded:
                ref_rows.append((r, b, cid, c.rounding_tol_mm))

    t1_rows = list(fixed_rows)
    t1_cids: list[str | None] = [None] * len(fixed_rows)
    for cid, rlist in hard_rows_by_id.items():
        for r, b in rlist:
            t1_rows.append((r, b))
            t1_cids.append(cid)

    if t1_rows:
        A1 = np.vstack([r for r, _ in t1_rows])
        b1 = np.asarray([b for _, b in t1_rows], dtype=float)
    else:
        A1 = np.zeros((0, n), dtype=float)
        b1 = np.zeros(0, dtype=float)

    u1, Z1, rank1, res1 = _svd_solve_and_nullspace(A1, b1, u0)

    # Check Tier-1 conflicts & compute minimal conflicting sets if infeasible.
    conflicts: list[ConflictSet] = []
    conflicting_vars: set[int] = set()
    if res1.size and float(np.max(np.abs(res1))) > hard_tol_mm:
        conflicts = explain_conflicts(model, hard_rows_by_id, fixed_rows, u0, tol_mm=hard_tol_mm)
        for cf in conflicts:
            for cid in cf.constraint_ids:
                for r, _ in hard_rows_by_id.get(cid, []):
                    conflicting_vars.update(int(i) for i in np.flatnonzero(np.abs(r) > 1e-12))

    # --- Tier 2: Soft constraints solved strictly inside Tier-1 nullspace Z1 ---
    if soft_rows and Z1.shape[1] > 0:
        W2 = np.asarray([math.sqrt(max(w, 1e-4)) for _, _, w, _ in soft_rows], dtype=float)
        A2 = np.vstack([r for r, _, _, _ in soft_rows]) * W2[:, None]
        b2 = np.asarray([b for _, b, _, _ in soft_rows], dtype=float) * W2
        M2 = A2 @ Z1
        rhs2 = b2 - A2 @ u1
        z2_0 = np.zeros(Z1.shape[1], dtype=float)
        z2, Z2_sub, _, _ = _svd_solve_and_nullspace(M2, rhs2, z2_0)
        u2 = u1 + Z1 @ z2
        Z2 = Z1 @ Z2_sub if Z2_sub.shape[1] > 0 else np.zeros((n, 0), dtype=float)
    else:
        u2 = u1
        Z2 = Z1

    # --- Tier 3: Image-evidence anchors & measured thickness anchors inside remaining nullspace Z2 ---
    if Z2.shape[1] > 0:
        t3_rows: list[np.ndarray] = []
        t3_rhs: list[float] = []
        tr = model.transform
        for aid in ax_ids:
            ax = model.axes[aid]
            idx = vmap[("axis", aid)]
            if ax.evidence_px is not None and ax.orientation in ("v", "h"):
                target_mm = tr.to_mm(ax.evidence_px, 0.0)[0] if ax.orientation == "v" else tr.to_mm(0.0, ax.evidence_px)[1]
                r = np.zeros(n, dtype=float)
                r[idx] = 1.0
                t3_rows.append(r)
                t3_rhs.append(target_mm)
            else:
                # Weak anchor to current position so unconstrained variables don't drift.
                r = np.zeros(n, dtype=float)
                r[idx] = 0.2
                t3_rows.append(r)
                t3_rhs.append(0.2 * ax.pos_mm)
        for tid in tc_ids:
            tc = model.thickness_classes[tid]
            idx = vmap[("thickness", tid)]
            r = np.zeros(n, dtype=float)
            r[idx] = 1.5  # soft anchor to measured thickness
            t3_rows.append(r)
            t3_rhs.append(1.5 * tc.measured_mm)
        if t3_rows:
            A3 = np.vstack(t3_rows)
            b3 = np.asarray(t3_rhs, dtype=float)
            M3 = A3 @ Z2
            rhs3 = b3 - A3 @ u2
            z3, _, _, _ = np.linalg.lstsq(M3, rhs3, rcond=None)
            u_final = u2 + Z2 @ z3
        else:
            u_final = u2
    else:
        u_final = u2

    # --- Write solved values back to DatumModel (never silently clamp thicknesses!) ---
    for aid in ax_ids:
        model.axes[aid].pos_mm = float(u_final[vmap[("axis", aid)]])
    thickness_violations: list[str] = []
    for tid in tc_ids:
        tc = model.thickness_classes[tid]
        val = float(u_final[vmap[("thickness", tid)]])
        model.set_thickness(tid, val)
        if val < 20.0 or val > 1000.0:
            thickness_violations.append(
                f"Thickness class {tid} ({tc.role}) solved to implausible {val:.1f} mm (measured {tc.measured_mm:.0f} mm)"
            )

    # --- Compute exact per-axis & per-class DOF status + residuals ---
    axis_status: dict[str, str] = {}
    for aid in ax_ids:
        idx = vmap[("axis", aid)]
        if idx in conflicting_vars:
            axis_status[aid] = "conflict"
        elif model.axes[aid].pinned:
            axis_status[aid] = "pinned"
        elif Z1.shape[1] == 0 or float(np.linalg.norm(Z1[idx, :])) < 1e-6:
            axis_status[aid] = "constrained"
        else:
            axis_status[aid] = "image_anchored"

    class_status: dict[str, str] = {}
    for tid in tc_ids:
        idx = vmap[("thickness", tid)]
        if idx in conflicting_vars:
            class_status[tid] = "conflict"
        elif model.thickness_classes[tid].locked:
            class_status[tid] = "locked"
        elif Z1.shape[1] == 0 or float(np.linalg.norm(Z1[idx, :])) < 1e-6:
            class_status[tid] = "constrained"
        else:
            class_status[tid] = "measured"

    c_residuals: dict[str, float] = {}
    for cid, rlist in hard_rows_by_id.items():
        errs = [float(r @ u_final - b) for r, b in rlist]
        c_residuals[cid] = round(max(errs, key=abs), 3) if errs else 0.0
    for r, b, _, cid in soft_rows:
        err = float(r @ u_final - b)
        prev = c_residuals.get(cid, 0.0)
        if abs(err) >= abs(prev):
            c_residuals[cid] = round(err, 3)

    ref_residuals: dict[str, float] = {}
    for r, b, cid, _ in ref_rows:
        err = float(r @ u_final - b)
        prev = ref_residuals.get(cid, 0.0)
        if abs(err) >= abs(prev):
            ref_residuals[cid] = round(err, 3)

    merge_report = [
        f"{aid}: merged {len(ax.merge_shifts_mm)}x (max shift {max(ax.merge_shifts_mm, key=abs):+.1f} mm)"
        for aid, ax in model.axes.items() if ax.merge_shifts_mm
    ]

    sc = SolveCache(
        converged=(len(conflicts) == 0 and len(thickness_violations) == 0),
        solve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        total_vars=n,
        rank_hard=rank1,
        remaining_dof=int(Z1.shape[1]),
        axis_status=axis_status,
        class_status=class_status,
        constraint_residuals_mm=c_residuals,
        reference_residuals_mm=ref_residuals,
        conflicts=conflicts,
        thickness_violations=thickness_violations,
        merge_report=merge_report,
    )
    model.solve_cache = sc
    return sc


# --- Outer robust log(k) area calibration (dimensionless plans only!) -----------------------------


def calibrate_scale_from_areas(
    model: DatumModel,
    min_rooms: int = 3,
    max_rel_residual: float = 0.05,
    max_iters: int = 3,
) -> tuple[bool, float, str]:
    """Robustly calibrate isotropic scale `k` from single-room written areas (`m²`).

    Per design guards:
    - Refuses if the model already has hard linear constraints or locked scale.
    - Fits `log(k) = median(0.5 * log(target_m2 / actual_m2))` over inner-face room areas.
    - Requires >= `min_rooms` rooms within `max_rel_residual` (5%) consensus; refuses if spread is too wide.
    - Iterates 2-3 passes because inner-face area depends on wall thickness.
    - Tags provenance as `estimated(area_calibration)` (never promotes to hard!).
    """
    if model.transform.scale_locked:
        return False, 1.0, "scale is locked; skipped area calibration"
    if any(c.priority == "hard" and c.kind in ("distance", "dim_chain") for c in model.constraints.values()):
        return False, 1.0, "hard linear dimensions present; skipped area calibration"

    room_targets = [(rid, r.label_mm, r.written_area_m2) for rid, r in model.rooms.items()
                    if r.label_mm is not None and r.written_area_m2 is not None and r.written_area_m2 >= 1.5]
    if len(room_targets) < min_rooms:
        return False, 1.0, f"need >= {min_rooms} single-area rooms for calibration (found {len(room_targets)})"

    cum_k = 1.0
    for _ in range(max_iters):
        holes = model.derive_rooms()
        if not holes:
            return False, cum_k, "no closed rooms derived"
        log_ks: list[float] = []
        for poly in holes:
            hits = [(rid, wa) for rid, pt, wa in room_targets if poly.contains(Point(pt))]
            if len(hits) != 1:
                continue  # skip merged / open-plan rooms
            actual_m2 = poly.area / 1e6
            if actual_m2 < 0.5:
                continue
            log_ks.append(0.5 * math.log(hits[0][1] / actual_m2))
        if len(log_ks) < min_rooms:
            return False, cum_k, f"only {len(log_ks)} isolated rooms matched written areas (< {min_rooms})"
        med = float(np.median(log_ks))
        inliers = [lk for lk in log_ks if abs(math.exp(lk - med) - 1.0) <= max_rel_residual]
        if len(inliers) < min_rooms:
            return False, cum_k, f"room area spread too wide ({len(inliers)}/{len(log_ks)} within {max_rel_residual:.0%})"
        k = math.exp(float(np.median(inliers)))
        if not (0.5 <= k <= 2.0):
            return False, cum_k, f"implausible area scale factor {k:.3f}"
        # Apply isotropic scale factor `k` around origin to axes, free walls, and room labels (thicknesses stay physical).
        model.transform.sx *= k
        model.transform.sy *= k
        for ax in model.axes.values():
            ax.pos_mm *= k
            ax.provenance = Provenance(source="estimated(area_calibration)", evidence_ids=ax.provenance.evidence_ids, confidence=0.75)
        for fw in model.free_walls.values():
            fw.a_mm = (fw.a_mm[0] * k, fw.a_mm[1] * k)
            fw.b_mm = (fw.b_mm[0] * k, fw.b_mm[1] * k)
        for o in model.openings.values():
            o.offset_mm *= k
            o.anchor_offset_mm *= k
        for rec in model.rooms.values():
            if rec.label_mm is not None:
                rec.label_mm = (rec.label_mm[0] * k, rec.label_mm[1] * k)
        room_targets = [(rid, (pt[0] * k, pt[1] * k), wa) for rid, pt, wa in room_targets]
        cum_k *= k
        if abs(k - 1.0) < 0.002:
            break

    model.transform.scale_source = "estimated(area_calibration)"
    solve_datum(model)
    return True, cum_k, f"calibrated isotropic scale by {cum_k:.4f}x from consistent room areas"
