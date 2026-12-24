# -*- coding: utf-8 -*-
"""
安全部署《极昼星蝶 · 洛天依》路易斯单人替换 VPK 至 L4D2 游戏目录：
1. 先将原 left4dead2/addonlist.txt 完整字节备份至工程 rollback/addonlist_pre_deploy.txt.bak；
2. 复制成品中文 VPK 至 left4dead2/addons/ 并逐字节校验 SHA-256 一致性；
3. 以 L4D2 中文 Windows 原生 GBK (CP936) 编码安全更新 addonlist.txt：
   - 停用已检测到的唯一冲突旧 Louis MOD ("月谣夜华替换路易斯.vpk" -> "0"，绝不删除原文件)；
   - 启用新包 ("【求生之路2】极昼星蝶洛天依_路易斯替换_1.0.0.vpk" -> "1")；
4. 部署后复扫全部已启用 VPK，断言 Louis 资产零冲突且新 VPK 唯一启用。
"""
from __future__ import annotations

import hashlib
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import luotianyi_config as cfg

sys.path.insert(0, str(cfg.SUGAR_8IN1_DIR / "scripts"))
from config_8in1 import read_vpk_index  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    src_vpk = cfg.DELIVERY_DIR / cfg.DELIVERY_VPK_NAME
    assert src_vpk.is_file(), f"Missing delivery VPK: {src_vpk}"

    l4d2_dir = cfg.L4D2_DIR / "left4dead2"
    addons_dir = l4d2_dir / "addons"
    addonlist_p = l4d2_dir / "addonlist.txt"
    assert addons_dir.is_dir() and addonlist_p.is_file()

    # 1. 先备份原 addonlist.txt
    cfg.ROLLBACK_DIR.mkdir(parents=True, exist_ok=True)
    bak_p = cfg.ROLLBACK_DIR / "addonlist_pre_deploy.txt.bak"
    shutil.copy2(addonlist_p, bak_p)
    orig_al_sha = sha256_file(addonlist_p)
    assert sha256_file(bak_p) == orig_al_sha
    print(f"  [Backup] addonlist.txt -> {bak_p} (SHA-256={orig_al_sha[:16]}...)")

    # 2. 复制成品 VPK 至 addons 并核对 SHA-256
    dst_vpk = addons_dir / cfg.DELIVERY_VPK_NAME
    src_sha = sha256_file(src_vpk)
    shutil.copy2(src_vpk, dst_vpk)
    dst_sha = sha256_file(dst_vpk)
    assert dst_sha == src_sha, f"Deployed VPK SHA-256 mismatch: {dst_sha} != {src_sha}"
    print(f"  [Copy VPK] -> {dst_vpk} ({dst_vpk.stat().st_size / 1048576:.2f} MB, SHA-256 MATCH)")

    # 3. 逐行以 GBK 编码安全更新 addonlist.txt（停用旧 Louis 冲突项 + 启用本包，保留其余行原样字节）
    raw_lines = addonlist_p.read_bytes().split(b"\n")
    new_lines: list[bytes] = []
    target_name = cfg.DELIVERY_VPK_NAME
    target_found = False
    disabled_conflicts: list[str] = []

    for b in raw_lines:
        try:
            s = b.decode("gbk")
        except UnicodeDecodeError:
            s = b.decode("utf-8", errors="replace")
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
                        _, idx = read_vpk_index(vp)
                        if any(tok in k.lower() for k in idx for tok in ("survivor_manager", "v_arms_louis", "s_panel_manager", "select_louis")):
                            disabled_conflicts.append(nm)
                            new_lines.append(f'{indent}"{nm}"{sep}"0"{tail}'.encode("gbk"))
                            continue
                    except Exception:
                        pass
        new_lines.append(b)

    if not target_found:
        # 插在末尾 '}' 之前一行
        close_idx = next(i for i in range(len(new_lines) - 1, -1, -1) if new_lines[i].strip() == b"}")
        entry_b = f'\t"{target_name}"\t\t"1"'.encode("gbk")
        new_lines.insert(close_idx, entry_b)

    addonlist_p.write_bytes(b"\n".join(new_lines))
    print(f"  [addonlist.txt] Disabled conflicting Louis MODs: {disabled_conflicts}")
    print(f"  [addonlist.txt] Enabled new MOD: {target_name}")

    # 4. 部署后复验：解析全部已启用条目，确认 Louis 资产有且仅有本包启用（0 冲突！）
    verify_raw = addonlist_p.read_bytes()
    assert not verify_raw.startswith(b"\xef\xbb\xbf"), "addonlist.txt must not have BOM"
    louis_enabled = []
    for b in verify_raw.split(b"\n"):
        try:
            s = b.decode("gbk")
        except UnicodeDecodeError:
            s = b.decode("utf-8", errors="replace")
        m = re.match(r'^\s*"([^"]+)"\s+"([01])"', s)
        if m and m.group(2) == "1":
            nm = m.group(1)
            vp = addons_dir / nm.replace("\\", "/")
            if vp.is_file():
                try:
                    _, idx = read_vpk_index(vp)
                    if any(tok in k.lower() for k in idx for tok in ("survivor_manager", "v_arms_louis", "s_panel_manager", "select_louis")):
                        louis_enabled.append(nm)
                except Exception:
                    pass

    assert louis_enabled == [target_name], f"Expected sole enabled Louis MOD [{target_name}], got {louis_enabled}"
    print(f"  [Post-Deploy Audit PASS] Sole active Louis MOD = {louis_enabled} (0 conflicts!)")
    print("=== DEPLOY TO L4D2 COMPLETED ===")


if __name__ == "__main__":
    main()
