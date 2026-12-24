---
name: blender-bridge
description: Interactive Blender 4.x/5.x bridge and persistent headless worker workflow for scene/material/mesh inspection, multi-angle capture, face orientation & texture diagnostics, and safe snapshots.
---

# AGY Blender Bridge Skill

Use this skill whenever driving Blender through `agy-blender` (`blender_status`, `blender_worker`, `blender_do`, `blender_see`, `blender_watch`, `blender_inspect`, `blender_cmd`, `blender_headless`, `blender_txn`).

## Recommended Workflow

1. **Check environment**: Call `blender_status(op="status")` to verify installed Blender versions (defaults to Blender 5.3.0 when available) and active sessions.
2. **Start a persistent headless session**:
   ```json
   {"op": "start", "name": "work", "file": "path/to/scene.blend", "engine": "keep"}
   ```
   The session keeps `.blend` data and kernel `K` loaded across calls (`0-5ms` script overhead).
3. **Inspect before editing**:
   - `blender_inspect(target="scene", session="work")`
   - `blender_inspect(target="object", name="<obj>", session="work")`
   - `blender_inspect(target="materials", name="<obj>", session="work")` — reports `surface_render_method`, `use_backface_culling`, texture paths, and pixel alpha distribution (`zero_pct`, `semi_pct`, `full_pct`).
   - `blender_inspect(target="coplanar", name="<obj>", session="work")` — finds duplicate/overlapping coplanar triangles by same vs opposite winding.
   - `blender_inspect(target="node_type", name="ShaderNodeMix", property_overrides={"data_type": "RGBA"}, session="work")`
4. **Take a snapshot before destructive edits**:
   `blender_txn(op="snapshot", session="work", label="before_fix")`
5. **Diagnostic Capture (`blender_see` & `blender_watch`)**:
   - `view_mode="texture"` (`FLAT` shading, `TEXTURE` color) — verify raw textures and UVs without lighting bias.
   - `view_mode="eevee"` (with optional `test_lights` and `world_strength`) — verify real alpha blending/clipping and dynamic lighting transitions.
   - `view_mode="backface"` — verify backface culling behavior.
   - `view_mode="face_orientation"` — temporary blue (front) / red (back) shader override to spot flipped normals and double-sided coplanar overlays.
   - `blender_watch` — orbit camera or sweep frames and inspect per-frame `diff_from_prev` metrics to catch shading flicker or z-fighting.
6. **GUI Live Bridge (optional)**:
   Call `blender_status(op="launch", file="...")` to open Blender GUI with `AGY Blender Bridge` listening on port `29876`.
