"""Shared offline verification primitives (VVD, VPK CRC32/GBK filename, metadata/SOF0, VGUI, materials, split isolation).

Note: `verify_vpk()` at the bottom is a LEGACY project gate retained only for backward
compatibility. New projects MUST compose the generic atomic helpers (`verify_vvd_bytes`,
`verify_vpk_integrity`, `verify_addon_metadata`, `verify_vgui_entries`, `verify_materials_reachable`,
`verify_split_isolation`) alongside project-specific assertions.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_8in1 import (
    DELIVERY,
    GAME_STAGE,
    MATERIAL_DIR_QC,
    MATERIAL_REL,
    QA,
    SURVIVORS,
    inspect_mdl_bytes,
    read_vpk_index,
    read_vpk_payload,
)


def verify_vvd_bytes(vvd_bytes: bytes, mdl_checksum: int) -> dict:
    magic, ver, checksum, lods, lod0 = struct.unpack_from("<5i", vvd_bytes, 0)
    assert magic == 0x56534449 and ver == 4 and checksum == mdl_checksum, (magic, ver, checksum, mdl_checksum)
    vert_off = struct.unpack_from("<i", vvd_bytes, 56)[0]
    positions = {}
    mismatches = 0
    max_links = 0
    zmin = float("inf")
    for k in range(lod0):
        idx = vert_off + k * 48
        vals = struct.unpack_from("<3f4B3f", vvd_bytes, idx)
        n = vals[6]
        assert 1 <= n <= 3, n
        weights = {bone: w for bone, w in zip(vals[3 : 3 + n], vals[:n]) if w > 1e-7}
        assert math.isclose(sum(weights.values()), 1.0, abs_tol=1e-5)
        max_links = max(max_links, n)
        pos = tuple(round(v, 4) for v in vals[7:10])
        zmin = min(zmin, pos[2])
        prev = positions.setdefault(pos, weights)
        if set(weights) != set(prev) or max(abs(weights[key] - prev[key]) for key in weights) > 1e-5:
            mismatches += 1
    return {
        "vertices": lod0,
        "maximum_links": max_links,
        "coincident_vertices_with_different_weights": mismatches,
        "minimum_z": round(zmin, 4),
    }


def inspect_jpeg_sof(jpg_bytes: bytes) -> dict:
    """Parse JPEG markers to verify Baseline (SOF0=True, SOF2=False), RGB 3-channel, and dimensions."""
    assert jpg_bytes[:2] == b"\xFF\xD8", "Not a valid JPEG (missing SOI 0xFFD8)"
    i = 2
    n = len(jpg_bytes)
    has_sof0 = False
    has_sof2 = False
    width = height = components = 0
    while i + 1 < n:
        if jpg_bytes[i] != 0xFF:
            i += 1
            continue
        while i < n and jpg_bytes[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = jpg_bytes[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            if marker == 0xD9:
                break
            continue
        if i + 2 > n:
            break
        seg_len = struct.unpack_from(">H", jpg_bytes, i)[0]
        if marker == 0xC0:
            has_sof0 = True
            _, height, width, components = struct.unpack_from(">BHHB", jpg_bytes, i + 2)
        elif marker == 0xC2:
            has_sof2 = True
            _, height, width, components = struct.unpack_from(">BHHB", jpg_bytes, i + 2)
        if marker == 0xDA:  # Start of Scan
            break
        i += seg_len
    return {
        "width": width,
        "height": height,
        "components": components,
        "SOF0": has_sof0,
        "SOF2": has_sof2,
        "is_baseline_rgb_256": (has_sof0 and not has_sof2 and components == 3 and width == 256 and height == 256),
    }


def verify_vpk_integrity(
    vpk_path: Path,
    max_gbk_name_bytes: int = 60,
    allow_pcf: bool = False,
) -> tuple[dict[str, bytes], dict]:
    """Generic Gate 1 check: GBK-encodable filename <= 60B, per-entry CRC32, zero dx80/sw.vtx, optional zero PCF."""
    vpk_path = Path(vpk_path)
    try:
        gbk_len = len(vpk_path.name.encode("gbk", errors="strict"))
    except UnicodeEncodeError as exc:
        raise AssertionError(f"VPK filename contains non-GBK characters (unsupported by L4D2): {vpk_path.name}") from exc
    assert gbk_len <= max_gbk_name_bytes, (
        f"VPK filename exceeds L4D2 safe GBK limit ({gbk_len}B > {max_gbk_name_bytes}B): {vpk_path.name}"
    )

    raw, entries = read_vpk_index(vpk_path)
    payloads: dict[str, bytes] = {}
    for key, ent in entries.items():
        crc = ent[0]
        data = read_vpk_payload(vpk_path, raw, ent)
        assert zlib.crc32(data) == crc, f"CRC mismatch in VPK {vpk_path.name}: {key}"
        payloads[key] = data

    bad_vtx = [k for k in payloads if k.endswith((".dx80.vtx", ".sw.vtx"))]
    assert not bad_vtx, f"Forbidden legacy VTX entries in {vpk_path.name}: {bad_vtx[:5]}"

    pcf_entries = [k for k in payloads if k.endswith(".pcf") or k.endswith("particles_manifest.txt")]
    if not allow_pcf:
        assert not pcf_entries, f"Zero-dep VPK must not contain particle files: {pcf_entries}"

    vpk_bytes = vpk_path.read_bytes()
    return payloads, {
        "vpk": vpk_path.name,
        "gbk_name_bytes": gbk_len,
        "bytes": len(vpk_bytes),
        "size_mb": round(len(vpk_bytes) / (1024 * 1024), 2),
        "sha256": hashlib.sha256(vpk_bytes).hexdigest(),
        "entries": len(payloads),
        "pcf_entries": len(pcf_entries),
    }


def verify_addon_metadata(payloads: dict[str, bytes]) -> dict:
    """Generic Gate 2 check: UTF-8 no-BOM addoninfo.txt + 256x256 Baseline RGB addonimage.jpg."""
    assert "addoninfo.txt" in payloads, "Missing addoninfo.txt in VPK root"
    info_raw = payloads["addoninfo.txt"]
    assert not info_raw.startswith(b"\xEF\xBB\xBF"), "addoninfo.txt must be UTF-8 WITHOUT BOM"
    info_raw.decode("utf-8")

    assert "addonimage.jpg" in payloads, "Missing addonimage.jpg in VPK root"
    jpg_info = inspect_jpeg_sof(payloads["addonimage.jpg"])
    assert jpg_info["is_baseline_rgb_256"], f"Invalid addonimage.jpg (require 256x256 Baseline RGB): {jpg_info}"
    return {"addoninfo_utf8_no_bom": True, "addonimage": jpg_info}


def verify_vgui_entries(
    payloads: dict[str, bytes],
    surv_keys: list[str] | tuple[str, ...],
    expect_square_size: int = 512,
) -> dict:
    """Generic Gate 9 VGUI check: 512x512 Clamp (0x000C) for panel/select, 512x256 Clamp+Alpha (0x200C) for incap."""
    spec_by_key = {s.key: s for s in SURVIVORS}
    checked = 0
    for key in surv_keys:
        spec = spec_by_key[key]
        checks = (
            (spec.vgui_panel, (expect_square_size, expect_square_size), 0x000C),
            (spec.vgui_select, (expect_square_size, expect_square_size), 0x000C),
            (spec.vgui_incap, (expect_square_size, expect_square_size // 2), 0x200C),
        )
        for vk, exp_size, req_flags in checks:
            vmt_k = f"materials/vgui/{vk}.vmt"
            vtf_k = f"materials/vgui/{vk}.vtf"
            assert vmt_k in payloads and vtf_k in payloads, f"Missing VGUI pair: {vmt_k} / {vtf_k}"
            magic, major, minor, hdr, w, h, flags = struct.unpack_from("<4sIIIHHI", payloads[vtf_k])
            mips = payloads[vtf_k][56]
            full_mips = int(max(w, h)).bit_length()
            assert magic == b"VTF\0" and (major, minor) == (7, 2), (vtf_k, magic, major, minor)
            assert (w, h) == exp_size, (vtf_k, (w, h), exp_size)
            assert (flags & req_flags) == req_flags, (vtf_k, hex(flags), hex(req_flags))
            assert mips == full_mips, (
                f"{vtf_k}: VGUI VTF must contain full mipmap chain (got mips={mips}, expected {full_mips}) "
                "to prevent Source 1 CVTFTexture scratch-buffer residue on small HUD portraits"
            )
            assert f"vgui/{vk}".lower() in payloads[vmt_k].decode("ascii", "replace").lower(), vmt_k
            checked += 1
    return {"vgui_pairs_verified": checked, "square_size": expect_square_size}


BUILTIN_VTF_WHITELIST: frozenset[str] = frozenset({
    "materials/vgui/white.vtf",
    "materials/vgui/black.vtf",
    "materials/dev/null.vtf",
    "materials/effects/flat_normal.vtf",
})


def verify_materials_reachable(
    payloads: dict[str, bytes],
    mat_prefix: str,
    require_nodecal_3p: bool = True,
    allow_pbr: bool = False,
    builtin_whitelist: set[str] | frozenset[str] | None = None,
) -> dict:
    """Generic Gate 9 material audit: 0 missing VTF, 0 orphan VTF, 3P $nodecal 1, optional zero PBR/NekoToon."""
    pfx = mat_prefix.lower().strip("/") + "/"
    vmt_keys = sorted(k for k in payloads if k.startswith(pfx) and k.endswith(".vmt"))
    vtf_keys = sorted(k for k in payloads if k.startswith(pfx) and k.endswith(".vtf"))
    assert vmt_keys, f"No VMT found under {pfx}"

    wl = set(BUILTIN_VTF_WHITELIST)
    if builtin_whitelist:
        wl |= {x.lower() for x in builtin_whitelist}

    tex_pat = re.compile(
        r'"\$(?:basetexture|bumpmap|mraotexture|emissiontexture|emissiveblendtexture|'
        r'emissiveblendbasetexture|emissiveblendflowtexture|lightwarptexture|selfillummask|'
        r'phongexponenttexture|detail)"\s+"([^"]+)"',
        re.I,
    )
    inc_pat = re.compile(r'\binclude\s+"([^"]+)"', re.I)
    nodecal_pat = re.compile(r'"?\$nodecal"?\s+"?1"?', re.I)

    referenced_vtfs: set[str] = set()
    missing_vtfs: list[tuple[str, str]] = []
    missing_includes: list[tuple[str, str]] = []
    missing_nodecal: list[str] = []
    pbr_vmts: list[str] = []

    vmt_texts: dict[str, str] = {mk: payloads[mk].decode("utf-8", "replace") for mk in vmt_keys}

    def _has_nodecal_recursive(mk: str, seen: set[str] | None = None) -> bool:
        seen = seen or set()
        if mk in seen or mk not in payloads:
            return False
        seen.add(mk)
        txt = vmt_texts.get(mk) or payloads[mk].decode("utf-8", "replace")
        if nodecal_pat.search(txt):
            return True
        head = txt.lstrip().splitlines()[0].strip().strip('"').lower() if txt.strip() else ""
        if head == "patch":
            for im in inc_pat.finditer(txt):
                inc_k = im.group(1).lower().replace("\\", "/").strip("/")
                if not inc_k.startswith("materials/"):
                    inc_k = "materials/" + inc_k
                if _has_nodecal_recursive(inc_k, seen):
                    return True
        return False

    for mk in vmt_keys:
        txt = vmt_texts[mk]
        head = txt.lstrip().splitlines()[0].strip().strip('"').lower() if txt.strip() else ""
        if not allow_pbr and head in ("pbr", "nekotoon"):
            pbr_vmts.append(mk)
        if head == "patch":
            for im in inc_pat.finditer(txt):
                inc_k = im.group(1).lower().replace("\\", "/").strip("/")
                if not inc_k.startswith("materials/"):
                    inc_k = "materials/" + inc_k
                if inc_k not in payloads:
                    missing_includes.append((mk, inc_k))
        if require_nodecal_3p and "models/survivors/" in mk and not _has_nodecal_recursive(mk):
            missing_nodecal.append(mk)
        for m in tex_pat.finditer(txt):
            ref = f"materials/{m.group(1).lower().replace(chr(92), '/').strip('/')}.vtf"
            referenced_vtfs.add(ref)
            if ref not in payloads and ref not in wl:
                missing_vtfs.append((mk, ref))

    orphan_vtfs = [vk for vk in vtf_keys if vk not in referenced_vtfs]
    assert not pbr_vmts, f"Zero-dep package contains PBR/NekoToon VMTs: {pbr_vmts[:5]}"
    assert not missing_includes, f"Patch VMTs reference missing include VMTs: {missing_includes[:5]}"
    assert not missing_nodecal, f"3P VMTs missing $nodecal 1: {missing_nodecal[:5]}"
    assert not missing_vtfs, f"Missing referenced VTFs: {missing_vtfs[:5]}"
    assert not orphan_vtfs, f"Orphan VTFs under {pfx}: {orphan_vtfs[:5]}"
    return {"vmts": len(vmt_keys), "vtfs": len(vtf_keys), "missing": 0, "orphans": 0}


def verify_split_isolation(
    vpk_paths_by_role: dict[str, Path],
    shared_whitelist: set[str] | None = None,
) -> dict:
    """Generic Gate 10 check: assert zero pairwise asset overlap across split survivor VPKs."""
    wl = {"addoninfo.txt", "addonimage.jpg"}
    if shared_whitelist:
        wl |= {k.lower() for k in shared_whitelist}

    keys_by_role: dict[str, set[str]] = {}
    hashes_by_role: dict[str, dict[str, str]] = {}
    for role, vp in vpk_paths_by_role.items():
        raw, entries = read_vpk_index(Path(vp))
        keys_by_role[role] = {k for k in entries if k not in wl}
        if shared_whitelist:
            hashes_by_role[role] = {
                k: hashlib.sha256(read_vpk_payload(Path(vp), raw, entries[k])).hexdigest()
                for k in entries
                if k in shared_whitelist
            }

    roles = sorted(keys_by_role.keys())
    overlaps = []
    pair_count = 0
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            pair_count += 1
            inter = sorted(keys_by_role[roles[i]] & keys_by_role[roles[j]])
            if inter:
                overlaps.append((roles[i], roles[j], inter[:5]))
    assert not overlaps, f"Split VPK pairwise asset overlap detected: {overlaps[:3]}"

    if shared_whitelist and len(roles) >= 2:
        ref_h = hashes_by_role[roles[0]]
        for r in roles[1:]:
            assert hashes_by_role[r] == ref_h, f"Shared whitelist byte mismatch between {roles[0]} and {r}"

    return {"roles": len(roles), "pairs_checked": pair_count, "overlaps": 0}


def verify_vpk(vpk_path: Path, expect_light: bool = True, report_dir: Path = QA) -> dict:
    """LEGACY sugar_8in1_remake-specific VPK verifier (hardcodes 126B/65B 1P/256 VGUI/sugar paths).
    DO NOT use in new projects; use verify_vpk_integrity + verify_addon_metadata + verify_vgui_entries instead.
    """
    raw, entries = read_vpk_index(vpk_path)
    payloads = {}
    for key, ent in entries.items():
        crc = ent[0]
        data = read_vpk_payload(vpk_path, raw, ent)
        assert zlib.crc32(data) == crc, f"CRC mismatch in VPK: {key}"
        payloads[key] = data

    assert "addoninfo.txt" in payloads

    # 1. Verify all 8 main survivors inside VPK
    surv_reports = {}
    for spec in SURVIVORS:
        base_rel = f"models/{spec.mdl_rel[:-4]}".lower()
        for ext in (".mdl", ".vvd", ".dx90.vtx", ".phy"):
            assert (base_rel + ext) in payloads, f"Missing {base_rel + ext}"
        info = inspect_mdl_bytes(payloads[base_rel + ".mdl"])
        vvd_info = verify_vvd_bytes(payloads[base_rel + ".vvd"], info["checksum"])
        assert len(info["bones"]) == 126, (spec.key, len(info["bones"]))
        procs = Counter(p for _, _, p in info["bones"])
        assert procs[2] == 20 and procs[5] == 28, (spec.key, procs)
        assert vvd_info["coincident_vertices_with_different_weights"] == 0, (spec.key, vvd_info)
        assert info["eye_position"] == (0.0, 0.0, 60.0), (spec.key, info["eye_position"])

        seq_names = [n for n, _, _ in info["sequences"]]
        assert len(seq_names) == spec.expected_official_seqs + 2, (spec.key, len(seq_names), spec.expected_official_seqs + 2)
        assert seq_names[0].lower() == spec.root_seq.lower(), (spec.key, seq_names[0], spec.root_seq)
        rag_idx = next(i for i, n in enumerate(seq_names) if n.lower() == "ragdoll")
        assert rag_idx == spec.expected_ragdoll_idx, (spec.key, rag_idx, spec.expected_ragdoll_idx)
        assert seq_names[-2:] == ["reference", "proportions"], (spec.key, seq_names[-2:])

        inc_lower = [x.lower().replace("\\", "/") for x in info["includes"]]
        assert inc_lower[0] == "models/survivors/anim_teenangst.mdl", (spec.key, inc_lower)
        assert inc_lower[1] == "models/survivors/gestures_teenangst.mdl", (spec.key, inc_lower)
        assert len(inc_lower) == len(spec.includemodels), (spec.key, inc_lower)

        # Verify 1P arms
        arm_base = f"models/{spec.arms_mdl_rel[:-4]}".lower()
        for ext in (".mdl", ".vvd", ".dx90.vtx"):
            assert (arm_base + ext) in payloads, f"Missing {arm_base + ext}"
        arm_info = inspect_mdl_bytes(payloads[arm_base + ".mdl"])
        arm_vvd = verify_vvd_bytes(payloads[arm_base + ".vvd"], arm_info["checksum"])
        assert len(arm_info["bones"]) == 65, (spec.key, len(arm_info["bones"]))
        assert arm_vvd["coincident_vertices_with_different_weights"] == 0

        # Verify 3x VGUI VTF + VMT
        for vk, exp_size in ((spec.vgui_panel, (256, 256)), (spec.vgui_incap, (512, 256)), (spec.vgui_select, (256, 256))):
            vmt_k = f"materials/vgui/{vk}.vmt"
            vtf_k = f"materials/vgui/{vk}.vtf"
            assert vmt_k in payloads and vtf_k in payloads, (spec.key, vk)
            magic, major, minor, hdr, w, h, flags = struct.unpack_from("<4sIIIHHI", payloads[vtf_k])
            assert magic == b"VTF\0" and (w, h) == exp_size, (vtf_k, w, h, exp_size)
            assert (flags & 0x000C) == 0x000C, (vtf_k, hex(flags))
            assert f"vgui/{vk}" in payloads[vmt_k].decode("ascii").lower()

        surv_reports[spec.key] = {
            "3p_bones": len(info["bones"]),
            "3p_vrd": procs[2],
            "3p_jiggle": procs[5],
            "3p_seqs": len(seq_names),
            "3p_ragdoll_idx": rag_idx,
            "3p_includes": info["includes"],
            "3p_vvd": vvd_info,
            "1p_bones": len(arm_info["bones"]),
            "1p_vvd": arm_vvd,
        }

    # 2. Verify optional _light models
    light_reports = {}
    if expect_light:
        for lname, exp_seqs in (("survivor_teenangst_light", 11), ("survivor_biker_light", 11)):
            base_rel = f"models/survivors/{lname}"
            for ext in (".mdl", ".vvd", ".dx90.vtx"):
                assert (base_rel + ext) in payloads, f"Missing {base_rel + ext}"
            info = inspect_mdl_bytes(payloads[base_rel + ".mdl"])
            vvd_info = verify_vvd_bytes(payloads[base_rel + ".vvd"], info["checksum"])
            assert len(info["bones"]) == 126
            assert len(info["sequences"]) == exp_seqs, (lname, len(info["sequences"]), exp_seqs)
            assert vvd_info["coincident_vertices_with_different_weights"] == 0
            light_reports[lname] = {
                "bones": len(info["bones"]),
                "seqs": [s[0] for s in info["sequences"]],
                "vvd": vvd_info,
            }

    # 3. Verify all 31 VMTs & 22 VTFs in materials/models/survivors/sugar_8in1_remake/
    mat_prefix = MATERIAL_REL.as_posix() + "/"
    vmt_keys = [k for k in payloads if k.startswith(mat_prefix) and k.endswith(".vmt")]
    vtf_keys = [k for k in payloads if k.startswith(mat_prefix) and k.endswith(".vtf")]
    assert len(vmt_keys) == 31, len(vmt_keys)
    assert len(vtf_keys) == 22, len(vtf_keys)
    for vk in vtf_keys:
        magic, major, minor, hdr, w, h = struct.unpack_from("<4sIIIHH", payloads[vk])
        assert magic == b"VTF\0" and major == 7 and 2 <= minor <= 5, (vk, magic, major, minor)
    for mk in vmt_keys:
        txt = payloads[mk].decode("ascii")
        assert MATERIAL_DIR_QC in txt, mk
        for m in re.finditer(r'"\$(?:basetexture|lightwarptexture|selfillummask)"\s+"([^"]+)"', txt, re.I):
            ref_vtf = f"materials/{m.group(1).lower().replace(chr(92), '/')}.vtf"
            assert ref_vtf in payloads, (mk, ref_vtf)

    vpk_bytes = vpk_path.read_bytes()
    report = {
        "vpk": str(vpk_path),
        "bytes": len(vpk_bytes),
        "sha256": hashlib.sha256(vpk_bytes).hexdigest(),
        "crc_verified_entries": len(payloads),
        "survivors": surv_reports,
        "light_models": light_reports,
        "materials": {"vmts": len(vmt_keys), "vtfs": len(vtf_keys)},
        "vgui_entries": len([k for k in payloads if k.startswith("materials/vgui/")]),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "verified_8in1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"VERIFICATION PASSED! {len(payloads)} entries CRC OK | 8 survivors + 8 arms + materials verified | SHA256={report['sha256']}")
    return report


if __name__ == "__main__":
    vpk_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DELIVERY / "sugar_8in1_remake_1_0_0.vpk"
    expect_light = "--no-light" not in sys.argv
    verify_vpk(vpk_arg, expect_light=expect_light)
