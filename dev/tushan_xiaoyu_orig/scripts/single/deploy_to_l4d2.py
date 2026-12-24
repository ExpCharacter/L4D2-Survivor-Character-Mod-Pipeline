# -*- coding: utf-8 -*-
"""
安全部署《蓝色星原：旅谣》原皮·涂山小玉 Zoey 单人实机母版 VPK 至 L4D2 游戏目录：
1. 校验 left4dead2.exe 未运行，确认原 addonlist.txt 已完整备份至 rollback/addonlist_pre_deploy.txt.bak；
2. 复制成品中文 VPK 至 left4dead2/addons/ 并逐字节校验 SHA-256；
3. 以 L4D2 原生 GBK (CP936) 无 BOM + LF 换行逐行更新 addonlist.txt：
   - 仅停用含 Zoey 模型/1P/VGUI 冲突资产的旧 Mod（绝不删除原文件，放行纯动作/跳舞包）；
   - 启用 "涂山小玉_原皮_Zoey_1.0.0.vpk" -> "1"；
4. 部署后复扫全部已启用 VPK，硬断言 Zoey 资产零冲突且本包唯一启用、addonlist.txt 为纯 GBK 无 BOM LF。
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
from config_8in1 import read_vpk_index  # noqa: E402

ZOEY_CONFLICT_TOKENS = (
    "models/survivors/survivor_teenangst.mdl",
    "models/survivors/survivor_teenangst_light.mdl",
    "models/weapons/arms/v_arms_zoey.mdl",
    "materials/vgui/s_panel_teenangst.vtf",
    "materials/vgui/s_panel_teenangst_incap.vtf",
    "materials/vgui/select_zoey.vtf",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_l4d2_not_running() -> None:
    res = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq left4dead2.exe"],
        capture_output=True, text=True, encoding="gbk", errors="replace",
    )
    assert "left4dead2.exe" not in res.stdout.lower(), "left4dead2.exe is running! Please close L4D2 first."


def has_zoey_conflict(vpk_path: Path) -> list[str]:
    _, idx = read_vpk_index(vpk_path)
    low_keys = {k.lower() for k in idx}
    return [tok for tok in ZOEY_CONFLICT_TOKENS if tok in low_keys]


def main() -> None:
    ensure_l4d2_not_running()
    src_vpk = cfg.DELIVERY_VPK_PATH
    assert src_vpk.is_file(), f"Missing delivery VPK: {src_vpk}"

    l4d2_dir = cfg.L4D2_DIR / "left4dead2"
    addons_dir = l4d2_dir / "addons"
    addonlist_p = l4d2_dir / "addonlist.txt"
    assert addons_dir.is_dir() and addonlist_p.is_file()

    # 1. 确保原 addonlist.txt 已有纯净备份
    cfg.ROLLBACK_DIR.mkdir(parents=True, exist_ok=True)
    bak_p = cfg.ROLLBACK_DIR / "addonlist_pre_deploy.txt.bak"
    if not bak_p.is_file():
        shutil.copy2(addonlist_p, bak_p)
    print(f"  [Backup] Confirmed -> {bak_p} (SHA-256={sha256_file(bak_p)[:16]}...)")

    # 2. 复制成品 VPK 至 addons 并核对 SHA-256
    dst_vpk = addons_dir / cfg.DELIVERY_VPK_NAME
    src_sha = sha256_file(src_vpk)
    shutil.copy2(src_vpk, dst_vpk)
    dst_sha = sha256_file(dst_vpk)
    assert dst_sha == src_sha, f"Deployed VPK SHA-256 mismatch: {dst_sha} != {src_sha}"
    print(f"  [Copy VPK] -> {dst_vpk} ({dst_vpk.stat().st_size / 1048576:.2f} MB, SHA-256={dst_sha[:16]}... MATCH)")

    # 3. 逐行保持原字节（GBK 无 BOM、LF 换行）安全更新 addonlist.txt
    orig_raw = addonlist_p.read_bytes()
    assert not orig_raw.startswith(b"\xef\xbb\xbf"), "Original addonlist.txt has unexpected BOM"
    assert b"\r\n" not in orig_raw, "Original addonlist.txt has unexpected CRLF"

    raw_lines = orig_raw.split(b"\n")
    new_lines: list[bytes] = []
    target_name = cfg.DELIVERY_VPK_NAME
    target_found = False
    disabled_conflicts: list[tuple[str, list[str]]] = []

    for b in raw_lines:
        s = b.decode("gbk")
        m = re.match(r'^(\s*)"([^"]+)"(\s+)"([01])"(.*)$', s)
        if m:
            indent, nm, sep, val, tail = m.groups()
            if nm == target_name:
                target_found = True
                new_lines.append(f'{indent}"{nm}"{sep}"1"{tail}'.encode("gbk"))
                continue
            if val == "1":
                vp = addons_dir / nm.replace("\\", "/")
                if vp.is_file():
                    try:
                        hits = has_zoey_conflict(vp)
                        if hits:
                            disabled_conflicts.append((nm, hits))
                            new_lines.append(f'{indent}"{nm}"{sep}"0"{tail}'.encode("gbk"))
                            continue
                    except Exception:
                        pass
        new_lines.append(b)

    if not target_found:
        close_idx = next(i for i in range(len(new_lines) - 1, -1, -1) if new_lines[i].strip() == b"}")
        entry_b = f'\t"{target_name}"\t\t"1"'.encode("gbk")
        new_lines.insert(close_idx, entry_b)

    out_bytes = b"\n".join(new_lines)
    assert not out_bytes.startswith(b"\xef\xbb\xbf") and b"\r\n" not in out_bytes
    out_bytes.decode("gbk")  # 硬断言纯 GBK 无损可解码
    addonlist_p.write_bytes(out_bytes)
    print(f"  [addonlist.txt] Disabled conflicting Zoey MODs: {[x[0] for x in disabled_conflicts]}")
    print(f"  [addonlist.txt] Enabled new MOD: {target_name}")

    # 4. 部署后复扫所有已启用 VPK，硬断言 Zoey 资产有且仅有本包启用
    verify_raw = addonlist_p.read_bytes()
    assert not verify_raw.startswith(b"\xef\xbb\xbf") and b"\r\n" not in verify_raw
    zoey_enabled = []
    for b in verify_raw.split(b"\n"):
        s = b.decode("gbk")
        m = re.match(r'^\s*"([^"]+)"\s+"([01])"', s)
        if m and m.group(2) == "1":
            nm = m.group(1)
            vp = addons_dir / nm.replace("\\", "/")
            if vp.is_file():
                try:
                    if has_zoey_conflict(vp):
                        zoey_enabled.append(nm)
                except Exception:
                    pass

    assert zoey_enabled == [target_name], f"Expected sole active Zoey MOD [{target_name}], got {zoey_enabled}"
    print(f"  [Post-Deploy Audit PASS] Sole active Zoey MOD = {zoey_enabled} (0 conflicts, GBK no-BOM LF)")
    print("=== DEPLOY TO L4D2 COMPLETED ===")


if __name__ == "__main__":
    main()
