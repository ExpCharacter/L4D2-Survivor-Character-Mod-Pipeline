"""Generate per-survivor sequence QCI files using Plan 1B Fusion (zero-clone, zero-collision, update-aligned)."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_8in1 import (
    L4D2_ROOT,
    OfficialVpkLoader,
    QA,
    QC_DIR,
    SBR_ROOT,
    SURVIVORS,
    _cstr,
    inspect_mdl_bytes,
    read_vpk_index,
    read_vpk_payload,
)

# Plan A2: Exact tail pad counts appended after official 0..N-1 (before reference/proportions)
# so all 616 real dance sequences (DanceMoves_1..265) align 1:1 (0 shift, 0 daily ACT collision)
# under xdReanimsBase (2121557118) + server dance packs (2965323932, 3172115491).
DANCE_ALIGN_PAD_COUNTS: dict[str, int] = {
    "zoey": 0,
    "rochelle": 7,
    "bill": 75,
    "coach": 98,
    "ellis": 144,
    "francis": 149,
    "louis": 149,
    "nick": 152,
}

DANCE_REQUIRED_WORKSHOP_VPKS: tuple[str, ...] = (
    "workshop/2121557118.vpk",
    "workshop/2965323932.vpk",
    "workshop/3172115491.vpk",
)
DANCE_OPTIONAL_WORKSHOP_VPKS: tuple[str, ...] = (
    "workshop/2947181894.vpk",
    "workshop/3034955125.vpk",
    "workshop/3315755498.vpk",
)

# Verified semantic equivalents strictly targeting female pools (Zoey / Rochelle)
# when the exact official slot name does not exist in anim_teenangst/gestures_teenangst/anim_producer/gestures_producer.
EXPLICIT_REMAPPED: dict[str, list[str]] = {
    "coach_run_pistol": ["Run_Pistol"],
    "coach_run_shotgun": ["Run_Shotgun", "Run_PumpShotgun"],
    "coach_adrenaline_use": ["adrenaline_use"],
    "limpwalk_shotgun": ["LimpWalk_PumpShotgun"],
    "limprun_shotgun": ["LimpRun_PumpShotgun"],
    "heal_self_standing_06": ["Heal_Self_Standing"],
    "idle_standing_rifle_01": ["Idle_Standing_Rifle"],
    "idle_standing_pistol_01": ["Idle_Standing_Pistol"],
    "idle_standing_smg_01": ["Idle_Standing_SMG"],
    "idle_standing_shotgun_01": ["Idle_Standing_Shotgun"],
    "idle_standing_sniper_01": ["Idle_Standing_Sniper"],
    "idle_standing_sniper_military_zoomed": ["Idle_Standing_Sniper_militaryZoomed"],
    "idle_crouching_sniper_military_zoomed": ["Idle_Crouching_Sniper_MilitaryZoomed"],
    "idle_injured_sniper_military_zoomed": ["Idle_Injured_Sniper_MilitaryZoomed"],
    "mechanic_aimmatrix_grenade_standing_ready": [
        "TeenAngst_AimMatrix_Grenade_Standing",
        "NamVet_AimMatrix_Grenade_Standing",
        "producer_AimMatrix_Grenade_Standing",
    ],
    "mechanic_aimmatrix_pistol_limpwalking": [
        "producer_AimMatrix_Rifle_LimpWalking",
        "TeenAngst_AimMatrix_Pistol_Walking",
    ],
    "namvet_aimmatrix_frying_pan_standing_calm": [
        "AimMatrix_Fry_Pan_Standing",
        "NamVet_AimMatrix_Frying_Pan_Standing_Calm",
    ],
    "gambler_aimmatrix_fryingpan_injured_standing": ["AimMatrix_Fry_Pan_Injured_Standing"],
    "coach_aimmatrix_frying_pan_injured_standing": ["AimMatrix_Fry_Pan_Injured_Standing"],
    "coach_aimmatrix_frying_pan_standing": ["AimMatrix_Fry_Pan_Standing"],
    "coach_aimmatrix_frying_pan_crouching": ["AimMatrix_Fry_Pan_Crouching"],
    "coach_aimmatrix_injured_shotgun_standing": [
        "TeenAngst_AimMatrix_PumpShotgun_Injured_Standing",
        "TeenAngst_AimMatrix_Shotgun_Injured_Standing",
    ],
    "coach_aimmatrix_injured_pistol_standing": [
        "TeenAngst_AimMatrix_Pistol_Injured_Standing",
        "producer_AimMatrix_Pistol_Injured_Standing",
    ],
    "coach_aimmatrix_rifle_injured": [
        "TeenAngst_AimMatrix_Rifle_Injured_Standing",
        "producer_AimMatrix_Rifle_Injured_Standing",
    ],
    "coach_aimmatrix_rifle_calm": [
        "TeenAngst_AimMatrix_Rifle_Standing_Calm",
        "producer_AimMatrix_Rifle_Standing_Calm",
    ],
    "coach_aimmatrix_injured_elites_standing": [
        "TeenAngst_AimMatrix_Elites_Injured_Standing",
        "producer_AimMatrix_Elites_Injured_Standing",
    ],
    "francis_aimmatrix_rifle_running": [
        "TeenAngst_AimMatrix_Rifle_Running",
        "producer_AimMatrix_Rifle_Running",
        "NamVet_AimMatrix_Rifle_Running",
    ],
    "namvet_aimmatrix_shoot_grenade_standing_ready": [
        "TeenAngst_AimMatrix_Shoot_Grenade_Standing_Ready",
    ],
    "namvet_aimmatrix_shoot_grenade_standing": [
        "TeenAngst_AimMatrix_Shoot_Grenade_Standing",
    ],
    "namvet_aimmatrix_pistol_standing": [
        "TeenAngst_Shoot_Pistol_Standing",
        "producer_AimMatrix_Pistol_Standing",
    ],
    "namvet_aimmatrix_pistol_standing_layer": [
        "TeenAngst_Shoot_Pistol_Standing_layer",
        "producer_AimMatrix_Pistol_Standing_layer",
    ],
    "namvet_aimmatrix_pistol_standing_arms": [
        "TeenAngst_Shoot_Pistol_Standing_arms",
        "producer_AimMatrix_Pistol_Standing_arms",
    ],
    "idle_incap_hanging_smokerchoke_germany": ["Idle_Incap_Hanging_SmokerChoke"],
    "death_10ab": ["Death_m10ab"],
    # Plan A2: 19 additional verified Zoey semantic equivalents (Zoey pool first)
    "namvet_head_no": ["TeenAngst_gesture_head_no"],
    "namvet_idle_firstaidkit_layer": ["TeenAngst_AimMatrix_FirstAidKit_Standing_layer"],
    "namvet_idle_firstaidkit_arms": ["TeenAngst_AimMatrix_FirstAidKit_Standing_arms"],
    "coach_aimmatrix_melee_shove_rifle_standing": ["NamVet_AimMatrix_Melee_Shove_Rifle_Standing"],
    "reload_standing_shotgun_loop1": ["Reload_Standing_Shotgun_loop"],
    "reload_standing_pumpshotgun_loop1": ["Reload_Standing_PumpShotgun_loop"],
    "heal_self_crouching": ["Heal_Self_Crouching_01"],
    "heal_incap_standing_02": ["Heal_Incap_Standing"],
    "coach_aimmatrix_chainsaw_injured_standing_layer": ["AimMatrix_chainsaw_Injured_layer"],
    "coach_aimmatrix_chainsaw_injured_standing_arms": ["AimMatrix_chainsaw_Injured_arms"],
    "coach_aimmatrix_chainsaw_injured_standing": ["AimMatrix_chainsaw_Injured"],
    "coach_aimmatrix_guitar_injured_standing": ["AimMatrix_GUITAR_Injured"],
    "producer_aimmatrix_sniper_militaryzoomed_standing_layer": ["AimMatrix_Sniper_military_Zoomed_Standing_layer"],
    "producer_aimmatrix_sniper_militaryzoomed_standing_arms": ["AimMatrix_Sniper_military_Zoomed_Standing_arms"],
    "producer_aimmatrix_sniper_militaryzoomed_injured_standing_layer": ["AimMatrix_Sniper_Military_Zoomed_Injured_Standing_layer"],
    "producer_aimmatrix_sniper_militaryzoomed_injured_standing_arms": ["AimMatrix_Sniper_Military_Zoomed_Injured_Standing_arms"],
    "producer_aimmatrix_sniper_militaryzoomed_standing": ["AimMatrix_Sniper_Military_Zoomed_Standing"],
    "producer_aimmatrix_sniper_militaryzoomed_injured_standing": ["AimMatrix_Sniper_Military_Zoomed_Injured_Standing"],
    "producer_aimmatrix_sniper_militaryzoomed_crouching": ["AimMatrix_Sniper_Military_Zoomed_Crouching"],
}

PREFIXES = (
    "mechanic_",
    "gambler_",
    "coach_",
    "namvet_",
    "biker_",
    "francis_",
    "manager_",
    "producer_",
    "teenangst_",
)


def read_raw_seq_details(mdl_bytes: bytes) -> list[dict]:
    """Parse mstudioseqdesc_t (212B) + mstudioautolayer_t (24B) directly per Valve studio.h (v49)."""
    numlocalseq, localseqindex = struct.unpack_from("<2i", mdl_bytes, 188)
    labels: list[str] = []
    for i in range(numlocalseq):
        base = localseqindex + i * 212
        lbl_idx = struct.unpack_from("<i", mdl_bytes, base + 4)[0]
        labels.append(_cstr(mdl_bytes, base + lbl_idx) if lbl_idx else "")

    out: list[dict] = []
    for i in range(numlocalseq):
        base = localseqindex + i * 212
        _, _, act_idx, flags = struct.unpack_from("<4i", mdl_bytes, base)
        numikrules, numautolayers, autolayerindex = struct.unpack_from("<3i", mdl_bytes, base + 144)
        autolayers = []
        for a in range(numautolayers):
            aoff = base + autolayerindex + a * 24
            iseq, ipose, aflags, start, peak, tail, end = struct.unpack_from("<hhiffff", mdl_bytes, aoff)
            tgt = labels[iseq] if 0 <= iseq < len(labels) else f"OOB({iseq})"
            autolayers.append(
                {
                    "iSequence": iseq,
                    "target": tgt,
                    "iPose": ipose,
                    "flags": aflags,
                    "frames": (round(start, 4), round(peak, 4), round(tail, 4), round(end, 4)),
                }
            )
        out.append(
            {
                "idx": i,
                "label": labels[i],
                "activity": _cstr(mdl_bytes, base + act_idx) if act_idx else "",
                "flags": flags,
                "is_override": bool(flags & 0x0800),
                "autolayers": autolayers,
            }
        )
    return out


def generate_candidates(vlabel: str) -> list[str]:
    """Generate ordered candidate sequence names (lowercase): exact match first, then Zoey/Rochelle semantic remaps."""
    lo = vlabel.lower()
    cands: list[str] = [lo]

    if "frying_pan" in lo:
        cands.append(lo.replace("frying_pan", "fry_pan"))
    if "fryingpan" in lo:
        cands.append(lo.replace("fryingpan", "fry_pan"))
    if "sniper_military_zoomed" in lo:
        cands.append(lo.replace("sniper_military_zoomed", "sniper_militaryzoomed"))

    if lo in EXPLICIT_REMAPPED:
        for x in EXPLICIT_REMAPPED[lo]:
            cands.append(x.lower())

    for pref in PREFIXES:
        if lo.startswith(pref):
            rest = lo[len(pref) :]
            if "sniper_military" in rest:
                r2 = (
                    rest.replace("_standing_zoom", "_zoomed_standing")
                    .replace("_crouching_zoom", "_zoomed_crouching")
                    .replace("_injured_standing_zoom", "_zoomed_injured_standing")
                )
                cands.extend([r2, "teenangst_" + r2, "producer_" + r2, rest])
            cands.extend(["teenangst_" + rest, rest, "producer_" + rest])
            for old, new in (
                ("injured_shotgun_standing", "shotgun_injured_standing"),
                ("injured_pistol_standing", "pistol_injured_standing"),
                ("injured_elites_standing", "elites_injured_standing"),
                ("rifle_injured", "rifle_injured_standing"),
                ("rifle_calm", "rifle_standing_calm"),
                ("gascan_injured", "gascan_injured_standing"),
            ):
                if old in rest:
                    r_sw = rest.replace(old, new)
                    cands.extend(["teenangst_" + r_sw, r_sw, "producer_" + r_sw])
            if "frying_pan" in rest:
                r3 = rest.replace("frying_pan", "fry_pan")
                cands.extend([r3, "teenangst_" + r3, "producer_" + r3])
            if "fryingpan" in rest:
                r3 = rest.replace("fryingpan", "fry_pan")
                cands.extend([r3, "teenangst_" + r3, "producer_" + r3])
            if rest.endswith("_standing") and ("_axe_" in rest or "_bat_" in rest):
                r4 = rest[: -len("_standing")]
                cands.extend(["teenangst_" + r4, r4, "producer_" + r4])
            # Names carried natively inside anim_producer.mdl (e.g. NamVet_/coach_/gambler_ female-rig variants)
            cands.extend(["namvet_" + rest, "coach_" + rest, "gambler_" + rest, "mechanic_" + rest])

    m = re.match(r"^(c\dm1_intro_)(gambler|mechanic|coach|namvet|biker|manager)$", lo)
    if m:
        cands.append(m.group(1) + "producer")

    if lo.endswith(("_namvet", "_biker", "_manager")):
        base = re.sub(r"_(namvet|biker|manager)$", "", lo)
        cands.extend([base + "_teenangst", base + "_producer"])

    seen: set[str] = set()
    uniq: list[str] = []
    for c in cands:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def _extract_zoey_blocks() -> tuple[str, str, str]:
    """Extract canonical Zoey root, ragdoll, and $collisionjoints blocks from dev/shared/sequences/animation_zoey.qci."""
    shared_zoey_qci = Path(__file__).resolve().parents[1] / "sequences" / "animation_zoey.qci"
    if shared_zoey_qci.is_file():
        zoey_txt = shared_zoey_qci.read_text(encoding="utf-8-sig")
        t0 = zoey_txt.index('$sequence "TeenAngst"')
        r0 = zoey_txt.index('$sequence "ragdoll"')
        d0 = zoey_txt.index('$declaresequence ')
        col0 = zoey_txt.index('$collisionjoints ')
        seq_root = zoey_txt[t0:r0].rstrip()
        seq_ragdoll = zoey_txt[r0:d0].rstrip()
        collision_block = zoey_txt[col0:].strip()
        return seq_root, seq_ragdoll, collision_block

    zoey_qc = (SBR_ROOT / "references/decompiled/survivors/survivor_teenangst.qc").read_text(encoding="utf-8-sig")
    t0 = zoey_qc.index('$sequence "TeenAngst"')
    r0 = zoey_qc.index('$sequence "ragdoll"')
    inc0 = zoey_qc.index('$includemodel "survivors/anim_TeenAngst.mdl"')
    col0 = zoey_qc.index('$collisionjoints "survivor_teenangst_physics.smd"')
    seq_root = zoey_qc[t0:r0].rstrip()
    seq_ragdoll = zoey_qc[r0:inc0].replace("survivor_teenangst_anims\\ragdoll.smd", "../shared/anims/ragdoll.smd").rstrip()
    collision_block = zoey_qc[col0:].strip().replace(
        '"survivor_teenangst_physics.smd"', '"../shared/survivor_teenangst_physics.smd"'
    )
    return seq_root, seq_ragdoll, collision_block


def _load_dll_activities() -> set[str]:
    acts: set[str] = set()
    for dll_name in ("server.dll", "client.dll"):
        p = L4D2_ROOT / "left4dead2" / "bin" / dll_name
        if p.is_file():
            data = p.read_bytes()
            acts.update(m.decode("ascii").lower() for m in re.findall(rb"(?<=\x00)(ACT_[A-Za-z0-9_]+)(?=\x00)", data))
    return acts


def parse_mdl_vm_fast(buf: bytes) -> dict:
    """Fast binary parser for Valve MDL v49 sequences & $includemodel headers (Gate 8 virtualmodel)."""
    localseq_count, localseq_index = struct.unpack_from("<2i", buf, 188)
    inc_count, inc_index = struct.unpack_from("<2i", buf, 336)

    seqs: list[dict] = []
    for i in range(localseq_count):
        base = localseq_index + i * 212
        _, lbl_idx, act_idx, flags = struct.unpack_from("<4i", buf, base)
        label = _cstr(buf, base + lbl_idx) if lbl_idx else ""
        actname = _cstr(buf, base + act_idx) if act_idx else ""
        seqs.append(
            {
                "local_idx": i,
                "label": label,
                "activity": actname,
                "flags": flags,
                "is_override": bool(flags & 0x0800),
            }
        )

    includes: list[str] = []
    for i in range(inc_count):
        base = inc_index + i * 8
        _, fn_off = struct.unpack_from("<2i", buf, base)
        fn = _cstr(buf, base + fn_off) if fn_off else ""
        includes.append(fn)

    return {"numlocalseq": localseq_count, "sequences": seqs, "includes": includes}


class DancePackVfs:
    """Layered MDL VFS mounting official 5-layer VPKs + installed xdReanims/dance workshop packs."""

    def __init__(self, official_loader: OfficialVpkLoader | None = None, addons_dir: Path | None = None) -> None:
        self.official = official_loader or OfficialVpkLoader()
        self.addons_dir = addons_dir or (L4D2_ROOT / "left4dead2" / "addons")
        self.available = all((self.addons_dir / rel).is_file() for rel in DANCE_REQUIRED_WORKSHOP_VPKS)
        self.overrides: dict[str, tuple[str, dict]] = {}
        self._official_cache: dict[str, tuple[str, dict]] = {}
        self.mounted_vpks: list[str] = []

        if self.available:
            for rel in DANCE_REQUIRED_WORKSHOP_VPKS + DANCE_OPTIONAL_WORKSHOP_VPKS:
                vp = self.addons_dir / rel
                if not vp.is_file():
                    continue
                self.mounted_vpks.append(rel)
                rb, entries = read_vpk_index(vp)
                for k in entries:
                    if k.endswith(".mdl") and any(x in k for x in ("survivors/", "xdreanims/", "mdreanims/")):
                        raw = read_vpk_payload(vp, rb, entries[k])
                        self.overrides[k.lower()] = (rel, parse_mdl_vm_fast(raw))

    def _norm(self, rel_path: str) -> str:
        norm = rel_path.lower().replace("\\", "/")
        return norm if norm.startswith("models/") else "models/" + norm

    def has(self, rel_path: str) -> bool:
        norm = self._norm(rel_path)
        if norm in self.overrides:
            return True
        return any(norm in entries for _, _, _, entries in self.official.layers)

    def read_mdl(self, rel_path: str) -> tuple[str, dict]:
        norm = self._norm(rel_path)
        if norm in self.overrides:
            vn, parsed = self.overrides[norm]
            return f"addon:{vn}", parsed
        if norm in self._official_cache:
            return self._official_cache[norm]
        sub, raw = self.official.read(norm)
        parsed = parse_mdl_vm_fast(raw)
        self._official_cache[norm] = (sub, parsed)
        return sub, parsed


def resolve_virtualmodel_valve(root_parsed: dict, vfs: DancePackVfs, dedup_models: bool = True) -> dict:
    """Simulate Valve studio_virtualmodel.cpp AppendModels sequence expansion with mdlhandle dedup."""
    vseqs: list[dict] = []
    loaded_groups: list[str] = []
    visited: set[str] = set()

    def append_group(src_tag: str, parsed: dict) -> None:
        prior_map: dict[str, int] = {}
        for idx, vs in enumerate(vseqs):
            k = vs["label"].lower()
            if k not in prior_map:
                prior_map[k] = idx

        for s in parsed["sequences"]:
            key = s["label"].lower()
            if key not in prior_map:
                vseqs.append(
                    {
                        "vidx": len(vseqs),
                        "label": s["label"],
                        "activity": s["activity"],
                        "flags": s["flags"],
                        "source_model": src_tag,
                        "source_local_idx": s["local_idx"],
                        "is_override": s["is_override"],
                    }
                )
            else:
                cur = vseqs[prior_map[key]]
                if cur["is_override"]:
                    cur["source_model"] = src_tag
                    cur["source_local_idx"] = s["local_idx"]
                    cur["activity"] = s["activity"]
                    cur["flags"] = s["flags"]
                    cur["is_override"] = s["is_override"]

        loaded_groups.append(src_tag)
        for inc_fn in parsed["includes"]:
            fn = inc_fn.lower().replace("\\", "/")
            if not fn.startswith("models/"):
                fn = "models/" + fn
            if dedup_models and fn in visited:
                continue
            if vfs.has(fn):
                visited.add(fn)
                sub, sub_parsed = vfs.read_mdl(fn)
                append_group(f"{sub}:{fn}", sub_parsed)

    append_group("<root>", root_parsed)
    return {"vseqs": vseqs, "groups": loaded_groups}


def verify_dance_pack_gate8(
    surv_key: str,
    root_parsed: dict,
    vfs: DancePackVfs,
    label: str = "",
) -> dict:
    """Gate 8: Assert 616/616 exact real-dance alignment (0 shift) and 0 daily ACT_* dance collisions."""
    tag = label or surv_key
    if not vfs.available:
        return {"skipped": True, "reason": "Dance workshop VPKs not installed locally"}

    spec = next(s for s in SURVIVORS if s.key == surv_key)
    _, van_parsed = vfs.read_mdl(f"models/{spec.mdl_rel}")
    van_v = resolve_virtualmodel_valve(van_parsed, vfs, dedup_models=True)["vseqs"]
    mod_v = resolve_virtualmodel_valve(root_parsed, vfs, dedup_models=True)["vseqs"]

    van_d1 = next(s["vidx"] for s in van_v if s["label"] == "DanceMoves_1")
    mod_d1 = next(s["vidx"] for s in mod_v if s["label"] == "DanceMoves_1")
    van_d = [
        (s["vidx"], s["label"], s["source_model"].split("/")[-1])
        for s in van_v
        if "dance" in s["source_model"].lower() and s["vidx"] >= van_d1
    ]
    mod_d = [
        (s["vidx"], s["label"], s["source_model"].split("/")[-1])
        for s in mod_v
        if "dance" in s["source_model"].lower() and s["vidx"] >= mod_d1
    ]
    assert len(van_d) == 616 and len(mod_d) == 616, (
        f"[{tag}] Expected 616 real dances, got van={len(van_d)} mod={len(mod_d)}"
    )
    matched = sum(1 for a, b in zip(van_d, mod_d) if a == b)
    assert matched == 616, (
        f"[{tag}] Gate 8 real-dance alignment failed: matched={matched}/616 "
        f"(van_D1={van_d1}..{van_d[-1][0]}, mod_D1={mod_d1}..{mod_d[-1][0]})"
    )

    collisions = [
        (s["vidx"], s["label"], s["activity"], mod_v[s["vidx"]]["label"], mod_v[s["vidx"]]["source_model"].split("/")[-1])
        for s in van_v
        if s["activity"]
        and "dance" not in s["source_model"].lower()
        and s["vidx"] < len(mod_v)
        and "dance" in mod_v[s["vidx"]]["source_model"].lower()
    ]
    assert not collisions, (
        f"[{tag}] Gate 8 daily ACT_* -> dance collision ({len(collisions)}): {collisions[:5]}"
    )

    return {
        "skipped": False,
        "van_dance_range": [van_d[0][0], van_d[-1][0]],
        "mod_dance_range": [mod_d[0][0], mod_d[-1][0]],
        "real_dance_matched": matched,
        "real_dance_total": len(van_d),
        "dance_shift": mod_d1 - van_d1,
        "daily_act_dance_collisions": 0,
    }


def generate_all() -> dict:
    loader = OfficialVpkLoader()
    assert loader.layers and loader.layers[0][0] == "update", "OfficialVpkLoader must mount 'update' layer first!"
    dance_vfs = DancePackVfs(loader)

    all_dll_acts = _load_dll_activities()

    # Load all candidate include model pools from latest 5-layer VPK stack
    pool_files = (
        "models/survivors/anim_teenangst.mdl",
        "models/survivors/gestures_teenangst.mdl",
        "models/survivors/anim_producer.mdl",
        "models/survivors/gestures_producer.mdl",
        "models/survivors/anim_namvet.mdl",
    )
    pools_cache: dict[str, dict[str, dict]] = {}
    for pf in pool_files:
        _, raw_b = loader.read(pf)
        dets = read_raw_seq_details(raw_b)
        pools_cache[pf] = {d["label"].lower(): d for d in dets if not d["is_override"]}

    seq_root_tmpl, seq_ragdoll_block, collision_block = _extract_zoey_blocks()
    QC_DIR.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)

    audit: dict[str, dict] = {}
    for spec in SURVIVORS:
        _, s_bytes = loader.read(f"models/{spec.mdl_rel}")
        official_entries: list[tuple[str, str, str]] = []  # (orig_name, act_name, source_rel)
        seen: set[str] = set()
        for d in read_raw_seq_details(s_bytes):
            nl = d["label"].lower()
            if nl not in seen:
                official_entries.append((d["label"], d["activity"], "models/" + spec.mdl_rel))
                seen.add(nl)
        for af in spec.official_anims:
            _, ab = loader.read(af)
            for d in read_raw_seq_details(ab):
                nl = d["label"].lower()
                if nl not in seen:
                    official_entries.append((d["label"], d["activity"], af))
                    seen.add(nl)

        assert len(official_entries) == spec.expected_official_seqs, (
            spec.key,
            len(official_entries),
            spec.expected_official_seqs,
        )
        rag_idx = next(i for i, (n, _, _) in enumerate(official_entries) if n.lower() == "ragdoll")
        assert rag_idx == spec.expected_ragdoll_idx, (spec.key, rag_idx, spec.expected_ragdoll_idx)

        root_seq_block = (
            seq_root_tmpl.replace('$sequence "TeenAngst"', f'$sequence "{spec.root_seq}"').replace(
                "survivor_teenangst_anims\\TeenAngst.smd", "../shared/anims/TeenAngst.smd"
            )
        )

        inc_paths = [f"models/{inc}".lower() for inc in spec.includemodels]
        zoey_pools = [(p, pools_cache[p]) for p in inc_paths if "teenangst" in p]
        producer_pools = [(p, pools_cache[p]) for p in inc_paths if "producer" in p]
        female_pools = [(p, pools_cache[p]) for p in inc_paths if "namvet" not in p]
        male_pools = [(p, pools_cache[p]) for p in inc_paths if "namvet" in p]

        # Reserve exact-name slots appearing later so remapped slots do not steal them unnecessarily.
        exact_slots_in_pool: dict[str, int] = {}
        for i, (orig_name, _, _) in enumerate(official_entries):
            if i == 0 or i == rag_idx:
                continue
            nl = orig_name.lower()
            for ppath, smap in female_pools + male_pools:
                if nl in smap:
                    exact_slots_in_pool.setdefault(nl, i)
                    break

        used_lower: set[str] = {spec.root_seq.lower(), "ragdoll"}
        body_lines: list[str] = []
        assigned: list[tuple[int, str, str, str, str, str]] = []  # (idx, orig, out, src_file, orig_act, src_path)
        src_counts: Counter[str] = Counter()
        remapped_examples: list[tuple[int, str, str, str]] = []

        for idx, (orig_name, orig_act, _) in enumerate(official_entries):
            if idx == 0:
                body_lines.append(root_seq_block)
                assigned.append((idx, orig_name, spec.root_seq, "<root>", orig_act, ""))
                src_counts["<root>"] += 1
                continue
            if idx == rag_idx:
                body_lines.append(seq_ragdoll_block)
                assigned.append((idx, orig_name, "ragdoll", "<root>", orig_act, ""))
                src_counts["<root>"] += 1
                continue

            if spec.key == "zoey":
                hit_p = next(p for p, sm in female_pools if orig_name.lower() in sm)
                real_lbl = pools_cache[hit_p][orig_name.lower()]["label"]
                assert real_lbl.lower() not in used_lower, (spec.key, idx, real_lbl)
                used_lower.add(real_lbl.lower())
                body_lines.append(f'$declaresequence "{real_lbl}"')
                assigned.append((idx, orig_name, real_lbl, hit_p.split("/")[-1], orig_act, hit_p))
                src_counts[hit_p.split("/")[-1]] += 1
                continue

            cands = generate_candidates(orig_name)
            chosen: tuple[str, str] | None = None

            # Stage 1 (Plan A2): Pool-first search — exhaust Zoey pools (exact + semantic remaps) before Rochelle pools,
            # while keeping allow_steal outside so we never steal a later exact-name slot when producer_pools has an exact match.
            for allow_steal in (False, True):
                for pool_group in (zoey_pools, producer_pools):
                    for cand in cands:
                        if cand in used_lower:
                            continue
                        if not allow_steal and cand != orig_name.lower() and exact_slots_in_pool.get(cand, -1) > idx:
                            continue
                        for ppath, smap in pool_group:
                            if cand in smap:
                                chosen = (ppath, smap[cand]["label"])
                                break
                        if chosen is not None:
                            break
                    if chosen is not None:
                        break
                if chosen is not None:
                    break

            # Stage 2: Only L4D1 3 men -> tail anim_namvet.mdl exact name
            if chosen is None and male_pools:
                for ppath, smap in male_pools:
                    if orig_name.lower() in smap and orig_name.lower() not in used_lower:
                        chosen = (ppath, smap[orig_name.lower()]["label"])
                        break

            # Stage 3: Unresolved 0-weight override shell (strict zero-collision)
            if chosen is None:
                out_name = orig_name
                if out_name.lower() in used_lower:
                    out_name = f"__unused_slot_{idx}"
                assert out_name.lower() not in used_lower
                used_lower.add(out_name.lower())
                body_lines.append(f'$declaresequence "{out_name}"')
                assigned.append((idx, orig_name, out_name, "<UNRESOLVED>", orig_act, ""))
                src_counts["<UNRESOLVED>"] += 1
            else:
                _, rlabel = chosen
                win_p = next(p for p, sm in female_pools + male_pools if rlabel.lower() in sm)
                assert rlabel.lower() not in used_lower, (spec.key, idx, rlabel)
                used_lower.add(rlabel.lower())
                body_lines.append(f'$declaresequence "{rlabel}"')
                win_file = win_p.split("/")[-1]
                assigned.append((idx, orig_name, rlabel, win_file, orig_act, win_p))
                src_counts[win_file] += 1
                if rlabel.lower() != orig_name.lower():
                    remapped_examples.append((idx, orig_name, rlabel, win_file))

        # Plan A2: Append harmless unique override pad slots after 0..N_official-1 (before reference/proportions)
        pad_count = DANCE_ALIGN_PAD_COUNTS[spec.key]
        pad_labels: list[str] = []
        for k in range(pad_count):
            pl = f"__dance_pad_{k:03d}"
            assert pl.lower() not in used_lower, (spec.key, pl)
            used_lower.add(pl.lower())
            body_lines.append(f'$declaresequence "{pl}"')
            pad_labels.append(pl)

        # Hard invariants before writing QCI:
        # 1. Zero duplicate sequence labels (including pads + tail reference/proportions)
        all_out_labels = [row[2] for row in assigned] + pad_labels + ["reference", "proportions"]
        all_out_labels_lower = [x.lower() for x in all_out_labels]
        assert len(all_out_labels_lower) == len(set(all_out_labels_lower)), f"[{spec.key}] Duplicate sequence labels!"

        # 2. Simulate complete virtualmodel & verify zero autolayer hits to unresolved shells or missing targets
        vmodel_map: dict[str, str] = {row[2].lower(): row[3] for row in assigned}
        for ppath, smap in female_pools + male_pools:
            pfile = ppath.split("/")[-1]
            for nl in smap:
                vmodel_map.setdefault(nl, pfile)

        al_hits_empty = []
        al_missing = []
        for idx, orig, out, src_file, _, src_p in assigned:
            if not src_p:
                continue
            det = pools_cache[src_p][out.lower()]
            for al in det["autolayers"]:
                tgt = al["target"]
                if tgt.startswith("OOB(") or tgt.lower() not in vmodel_map:
                    al_missing.append((idx, out, tgt))
                elif vmodel_map[tgt.lower()] == "<UNRESOLVED>":
                    al_hits_empty.append((idx, out, tgt))
        assert not al_hits_empty, f"[{spec.key}] Autolayers hit empty shell: {al_hits_empty[:5]}"
        assert not al_missing, f"[{spec.key}] Autolayers missing target: {al_missing[:5]}"

        # 3. Verify zero male-rig in L4D2 4 survivors and zero combat male-rig in L4D1 3 men
        if spec.key in ("zoey", "rochelle", "ellis", "nick", "coach"):
            assert src_counts.get("anim_namvet.mdl", 0) == 0, f"[{spec.key}] Unexpected male anim_namvet!"
        else:
            namvet_non_allowed = [
                (r[0], r[1], r[4])
                for r in assigned
                if r[3] == "anim_namvet.mdl"
                and not r[1].lower().startswith(("dlc1_", "fidget_scratch_"))
                and r[4] != ""
            ]
            assert not namvet_non_allowed, f"[{spec.key}] Combat/ACT male fallback: {namvet_non_allowed}"

        # 4. Gate 8: Simulate Valve virtualmodel_t with server dance packs (if installed locally)
        synth_seqs = []
        for si, slbl in enumerate(all_out_labels):
            is_real = si == 0 or si == rag_idx or slbl in ("reference", "proportions")
            fl = 0x41C if slbl == "proportions" else (0x400 if slbl == "reference" else (0x0 if is_real else 0x0800))
            synth_seqs.append(
                {
                    "local_idx": si,
                    "label": slbl,
                    "activity": "",
                    "flags": fl,
                    "is_override": bool(fl & 0x0800),
                }
            )
        synth_root = {
            "numlocalseq": len(synth_seqs),
            "sequences": synth_seqs,
            "includes": list(spec.includemodels),
        }
        gate8_res = verify_dance_pack_gate8(spec.key, synth_root, dance_vfs, label=f"qci_gen/{spec.key}")

        lines = body_lines + [
            "",
            '$sequence "reference" "../shared/ref.smd" fps 1 hidden',
            '$animation "a_proportions" "../shared/proportions.smd" subtract "reference" 0',
            '$sequence "proportions" "a_proportions" delta autoplay hidden',
            "",
        ]
        for inc in spec.includemodels:
            lines.append(f'$includemodel "{inc}"')
        lines.append("")
        lines.append(collision_block)

        out_qci = QC_DIR / f"animation_{spec.key}.qci"
        out_qci.write_text("\n".join(lines) + "\n", encoding="ascii")

        unres_list = [(r[0], r[1], r[4]) for r in assigned if r[3] == "<UNRESOLVED>"]
        unres_live = [u for u in unres_list if u[2] and u[2].lower() in all_dll_acts]
        unres_combat = [u for u in unres_live if not u[1].lower().startswith("fidget_")]
        assert not unres_combat, f"[{spec.key}] Combat live ACT unresolved: {unres_combat}"

        zoey_slots = src_counts.get("anim_teenangst.mdl", 0) + src_counts.get("gestures_teenangst.mdl", 0)
        zoey_pct = round(zoey_slots * 100.0 / len(official_entries), 1)

        audit[spec.key] = {
            "official_total": len(official_entries),
            "dance_pad_count": pad_count,
            "compiled_expected": len(official_entries) + pad_count + 2,
            "ragdoll_index": rag_idx,
            "includemodels": list(spec.includemodels),
            "duplicate_labels": 0,
            "local_clones": 0,
            "autolayer_hits_empty": 0,
            "autolayer_missing": 0,
            "zoey_pool_pct": zoey_pct,
            "gate8_dance_pack": gate8_res,
            "sources": dict(sorted(src_counts.items())),
            "unresolved_count": len(unres_list),
            "unresolved_live_fidget": unres_live,
            "unresolved_all": [u[1] for u in unres_list],
            "remapped_count": len(remapped_examples),
            "remapped_sample": remapped_examples[:30],
        }

    (QA / "sequence_audit_1b.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (QA / "sequence_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, info in audit.items():
        g8 = info["gate8_dance_pack"]
        g8_str = (
            "SKIP"
            if g8.get("skipped")
            else f"{g8['real_dance_matched']}/{g8['real_dance_total']} sh={g8['dance_shift']:+d} hit={g8['daily_act_dance_collisions']}"
        )
        print(
            f"[{k:8s}] off={info['official_total']:4d} +{info['dance_pad_count']:3d}pad -> {info['compiled_expected']:4d} | "
            f"rag={info['ragdoll_index']:2d} | zoey={info['zoey_pool_pct']:4.1f}% | g8=[{g8_str}] | "
            f"clones=0 | dups=0 | al_empty=0 | unres={info['unresolved_count']:2d} (fidget={len(info['unresolved_live_fidget'])}) | "
            f"src={info['sources']}"
        )
    return audit


if __name__ == "__main__":
    generate_all()
