# AGY Blender Bridge Rules

- **Inspect before modifying**: Always call `blender_inspect` (`scene`, `object`, `materials`, `coplanar`, `bpy_api`, `node_type`) before writing `bpy` scripts that reference object names, material slots, or Blender 5.x shader sockets.
- **Blender 4.x vs 5.x API**: Blender 5.x uses `BLENDER_EEVEE` (not `BLENDER_EEVEE_NEXT`) and `mat.surface_render_method` (`DITHERED` / `BLENDED`). Use `node_type` introspection for `ShaderNodeMix` sockets instead of indexing by `"A"`/`"B"`.
- **Snapshot before edits**: Use `blender_txn(op="snapshot")` before running destructive mesh, UV, material, or weight operations on an active `.blend`.
- **Headless-first**: Prefer `blender_worker` + `blender_do` + `blender_see` + `blender_watch` for fast persistent headless work; launch GUI via `blender_status(op="launch")` only when interactive viewport inspection is needed.
