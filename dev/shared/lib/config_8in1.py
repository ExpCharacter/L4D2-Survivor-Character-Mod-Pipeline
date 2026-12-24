"""Shared L4D2 survivor specifications, VPK/MDL readers, and workspace tool paths.

Note: Legacy project constants at the top are retained only for backward
compatibility with archived scripts. New projects MUST use WORKSPACE_ROOT,
NEKOMDL, VPK_EXE, SURVIVORS, OfficialVpkLoader, and inspect_mdl_bytes.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import struct
import sys
import tempfile

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = WORKSPACE_ROOT / "tools"
NEKOMDL = TOOLS_DIR / "nekomdl-v2.3.0" / "nekomdl.exe"
DEV_SHARED_DIR = WORKSPACE_ROOT / "dev" / "shared"

# Legacy project-relative constants (retained for old scripts importing config_8in1)
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
SHARED = SOURCE / "shared"
QC_DIR = SOURCE / "qc"
GAME_STAGE = ROOT / "game"
QA = ROOT / "qa"
DELIVERY = ROOT / "delivery"

# Legacy sugar constants (DEPRECATED: do not use in new projects)
SBR_ROOT = WORKSPACE_ROOT / "dev" / "sugar"
SBR_QC_EFFECTS = SBR_ROOT / "source" / "qc_effects"
SBR_QC_ARMS = SBR_ROOT / "source" / "qc_arms"
SBR_DELIVERY_124_DIR = SBR_ROOT / "delivery" / "sugar_biker_remake_1_2_4"
SBR_QA = SBR_ROOT / "qa"

TUTORIAL_ZOEY8 = WORKSPACE_ROOT / "新教程" / "zoey 1 to 8"
TUTORIAL_DECL_DIR = WORKSPACE_ROOT / "新教程" / "动画序列" / "L4D2人物动画阵列QCI(不换动画用)"
TUTORIAL_SWAP_DIR = TUTORIAL_ZOEY8 / "第三人称" / "animation"

L4D2_ROOT = Path(os.environ.get("L4D2_ROOT", r"D:\SteamLibrary\steamapps\common\Left 4 Dead 2"))
STUDIOMDL = L4D2_ROOT / "bin" / "studiomdl.exe"  # DEPRECATED: 3P/_light/1P MUST use NEKOMDL (2.3.0)
VPK_EXE = L4D2_ROOT / "bin" / "vpk.exe"

MATERIAL_REL = Path("materials/models/survivors/sugar_8in1_remake")  # DEPRECATED
MATERIAL_DIR_QC = "models/survivors/sugar_8in1_remake/"  # DEPRECATED
OLD_MATERIAL_DIR_QC = "models/survivors/sugar_biker_remake/"  # DEPRECATED

SOURCEIO_DIR = TOOLS_DIR / "_sourceio" / "SourceIO"


@dataclass(frozen=True)
class SurvivorSpec:
    key: str
    display_name: str
    mdl_rel: str           # under models/, e.g. survivors/survivor_teenangst.mdl
    official_anims: tuple
    root_seq: str
    includemodels: tuple
    arms_mdl_rel: str      # under models/, e.g. weapons/arms/v_arms_zoey.mdl
    vgui_panel: str        # HUD normal portrait (1:1)
    vgui_incap: str        # HUD incap portrait (2:1)
    vgui_select: str       # Lobby / character select portrait (1:1)
    expected_official_seqs: int
    expected_ragdoll_idx: int


SURVIVORS = (
    SurvivorSpec(
        key="zoey",
        display_name="Zoey",
        mdl_rel="survivors/survivor_teenangst.mdl",
        official_anims=("models/survivors/anim_teenangst.mdl", "models/survivors/gestures_teenangst.mdl"),
        root_seq="TeenAngst",
        includemodels=("survivors/anim_teenangst.mdl", "survivors/gestures_TeenAngst.mdl"),
        arms_mdl_rel="weapons/arms/v_arms_zoey.mdl",
        vgui_panel="s_panel_teenangst",
        vgui_incap="s_panel_teenangst_incap",
        vgui_select="select_zoey",
        expected_official_seqs=947,
        expected_ragdoll_idx=1,
    ),
    SurvivorSpec(
        key="bill",
        display_name="Bill",
        mdl_rel="survivors/survivor_namvet.mdl",
        official_anims=("models/survivors/anim_namvet.mdl", "models/survivors/gestures_namvet.mdl"),
        root_seq="NamVet",
        includemodels=(
            "survivors/anim_teenangst.mdl",
            "survivors/gestures_TeenAngst.mdl",
            "survivors/anim_producer.mdl",
            "survivors/gestures_producer.mdl",
            "survivors/anim_NamVet.mdl",
        ),
        arms_mdl_rel="weapons/arms/v_arms_bill.mdl",
        vgui_panel="s_panel_namvet",
        vgui_incap="s_panel_namvet_incap",
        vgui_select="select_bill",
        expected_official_seqs=1013,
        expected_ragdoll_idx=1,
    ),
    SurvivorSpec(
        key="francis",
        display_name="Francis",
        mdl_rel="survivors/survivor_biker.mdl",
        official_anims=("models/survivors/anim_biker.mdl", "models/survivors/gestures_biker.mdl"),
        root_seq="Biker",
        includemodels=(
            "survivors/anim_teenangst.mdl",
            "survivors/gestures_TeenAngst.mdl",
            "survivors/anim_producer.mdl",
            "survivors/gestures_producer.mdl",
            "survivors/anim_NamVet.mdl",
        ),
        arms_mdl_rel="weapons/arms/v_arms_francis.mdl",
        vgui_panel="s_panel_biker",
        vgui_incap="s_panel_biker_incap",
        vgui_select="select_francis",
        expected_official_seqs=1016,
        expected_ragdoll_idx=13,
    ),
    SurvivorSpec(
        key="louis",
        display_name="Louis",
        mdl_rel="survivors/survivor_manager.mdl",
        official_anims=("models/survivors/anim_biker.mdl", "models/survivors/gestures_biker.mdl"),
        root_seq="Manager",
        includemodels=(
            "survivors/anim_teenangst.mdl",
            "survivors/gestures_TeenAngst.mdl",
            "survivors/anim_producer.mdl",
            "survivors/gestures_producer.mdl",
            "survivors/anim_NamVet.mdl",
        ),
        arms_mdl_rel="weapons/arms/v_arms_louis.mdl",
        vgui_panel="s_panel_manager",
        vgui_incap="s_panel_manager_incap",
        vgui_select="select_louis",
        expected_official_seqs=1013,
        expected_ragdoll_idx=10,
    ),
    SurvivorSpec(
        key="rochelle",
        display_name="Rochelle",
        mdl_rel="survivors/survivor_producer.mdl",
        official_anims=("models/survivors/anim_producer.mdl", "models/survivors/gestures_producer.mdl"),
        root_seq="producer",
        includemodels=(
            "survivors/anim_teenangst.mdl",
            "survivors/gestures_TeenAngst.mdl",
            "survivors/anim_producer.mdl",
            "survivors/gestures_producer.mdl",
        ),
        arms_mdl_rel="weapons/arms/v_arms_producer_new.mdl",
        vgui_panel="s_panel_producer",
        vgui_incap="s_panel_producer_incap",
        vgui_select="s_panel_lobby_producer",
        expected_official_seqs=930,
        expected_ragdoll_idx=1,
    ),
    SurvivorSpec(
        key="nick",
        display_name="Nick",
        mdl_rel="survivors/survivor_gambler.mdl",
        official_anims=("models/survivors/anim_gambler.mdl", "models/survivors/gestures_gambler.mdl"),
        root_seq="gambler",
        includemodels=(
            "survivors/anim_teenangst.mdl",
            "survivors/gestures_TeenAngst.mdl",
            "survivors/anim_producer.mdl",
            "survivors/gestures_producer.mdl",
        ),
        arms_mdl_rel="weapons/arms/v_arms_gambler_new.mdl",
        vgui_panel="s_panel_gambler",
        vgui_incap="s_panel_gambler_incap",
        vgui_select="s_panel_lobby_gambler",
        expected_official_seqs=923,
        expected_ragdoll_idx=1,
    ),
    SurvivorSpec(
        key="coach",
        display_name="Coach",
        mdl_rel="survivors/survivor_coach.mdl",
        official_anims=("models/survivors/anim_coach.mdl", "models/survivors/gestures_coach.mdl"),
        root_seq="coach",
        includemodels=(
            "survivors/anim_teenangst.mdl",
            "survivors/gestures_TeenAngst.mdl",
            "survivors/anim_producer.mdl",
            "survivors/gestures_producer.mdl",
        ),
        arms_mdl_rel="weapons/arms/v_arms_coach_new.mdl",
        vgui_panel="s_panel_coach",
        vgui_incap="s_panel_coach_incap",
        vgui_select="s_panel_lobby_coach",
        expected_official_seqs=912,
        expected_ragdoll_idx=1,
    ),
    SurvivorSpec(
        key="ellis",
        display_name="Ellis",
        mdl_rel="survivors/survivor_mechanic.mdl",
        official_anims=("models/survivors/anim_mechanic.mdl", "models/survivors/gestures_mechanic.mdl"),
        root_seq="mechanic",
        includemodels=(
            "survivors/anim_teenangst.mdl",
            "survivors/gestures_TeenAngst.mdl",
            "survivors/anim_producer.mdl",
            "survivors/gestures_producer.mdl",
        ),
        arms_mdl_rel="weapons/arms/v_arms_mechanic_new.mdl",
        vgui_panel="s_panel_mechanic",
        vgui_incap="s_panel_mechanic_incap",
        vgui_select="s_panel_lobby_mechanic",
        expected_official_seqs=927,
        expected_ragdoll_idx=1,
    ),
)


def _cstr(buf: bytes, at: int) -> str:
    return buf[at : buf.index(b"\0", at)].decode("ascii", "replace")


def read_vpk_index(vpk_dir_path: Path) -> tuple[bytes, dict]:
    b = vpk_dir_path.read_bytes()
    sig, ver, tree_size = struct.unpack_from("<III", b)
    assert sig == 0x55AA1234 and ver in (1, 2), (vpk_dir_path, sig, ver)
    header_len = 12 if ver == 1 else 28
    off = header_len

    def nxt() -> str:
        nonlocal off
        val = _cstr(b, off)
        off += len(val) + 1
        return val

    entries = {}
    while ext := nxt():
        while parent := nxt():
            while name := nxt():
                crc, precount, archive, pos, length, marker = struct.unpack_from("<IHHIIH", b, off)
                off += 18
                pre = b[off : off + precount]
                off += precount
                assert marker == 0xFFFF
                key = ((parent + "/") if parent != " " else "") + name + "." + ext
                entries[key] = (crc, pre, archive, pos, length, header_len + tree_size)
    return b, entries


def read_vpk_payload(vpk_dir_path: Path, raw_dir_bytes: bytes, entry: tuple) -> bytes:
    _, pre, archive, pos, length, data_base = entry
    if archive == 0x7FFF:
        return pre + raw_dir_bytes[data_base + pos : data_base + pos + length]
    stem = vpk_dir_path.stem[:-4] if vpk_dir_path.stem.endswith("_dir") else vpk_dir_path.stem
    arc_path = vpk_dir_path.with_name(f"{stem}_{archive:03d}.vpk")
    with arc_path.open("rb") as f:
        f.seek(pos)
        return pre + f.read(length)


class OfficialVpkLoader:
    """Mounted layered reader over official L4D2 pak01_dir VPKs (update > dlc3 > dlc2 > dlc1 > base)."""

    def __init__(self):
        self.layers = []
        for sub in ("update", "left4dead2_dlc3", "left4dead2_dlc2", "left4dead2_dlc1", "left4dead2"):
            pak = L4D2_ROOT / sub / "pak01_dir.vpk"
            if pak.exists():
                rb, entries = read_vpk_index(pak)
                self.layers.append((sub, pak, rb, entries))

    def read(self, rel_path: str) -> tuple[str, bytes]:
        norm = rel_path.lower()
        for sub, pak, rb, entries in self.layers:
            if norm in entries:
                return sub, read_vpk_payload(pak, rb, entries[norm])
        raise KeyError(f"Official VPK asset not found: {rel_path}")

    def read_from_layer(self, layer_name: str, rel_path: str) -> bytes:
        """Read an asset strictly from a specific official VPK layer (e.g. 'update', 'left4dead2_dlc2', 'left4dead2')."""
        norm = rel_path.lower()
        for sub, pak, rb, entries in self.layers:
            if sub == layer_name:
                if norm in entries:
                    return read_vpk_payload(pak, rb, entries[norm])
                raise KeyError(f"Asset {rel_path!r} not found in layer {layer_name!r}")
        raise KeyError(f"Official VPK layer not mounted: {layer_name!r}")


def inspect_mdl_bytes(mdl_bytes: bytes) -> dict:
    if str(SOURCEIO_DIR) not in sys.path:
        sys.path.insert(0, str(SOURCEIO_DIR))
    from library.source1.mdl.v49.mdl_file import MdlV49

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        p = Path(td) / "inspect.mdl"
        p.write_bytes(mdl_bytes)
        mdl = MdlV49(p)
        mdl.read()
        inc_count = mdl.header.include_model_count
        inc_off = mdl.header.include_model_offset
        includes = []
        for i in range(inc_count):
            base = inc_off + i * 8
            lbl_off, fn_off = struct.unpack_from("<2i", mdl_bytes, base)
            fn = _cstr(mdl_bytes, base + fn_off) if fn_off else ""
            includes.append(fn)
        seqs = [(s.label, s.activity_name, int(s.flags)) for s in mdl.sequences]
        bones = [
            (b.name, int(b.flags), int(b.procedural_rule_type))
            for b in mdl.bones
        ]
        res = {
            "version": int(mdl.header.version),
            "checksum": int(mdl.header.checksum),
            "bones": bones,
            "sequences": seqs,
            "local_anims": [a.name for a in mdl.anim_descs],
            "includes": includes,
            "eye_position": tuple(round(float(x), 4) for x in mdl.header.eye_position),
        }
        del mdl
        return res
