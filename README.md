# d-integral — GPU wave diffusion on an Android phone

Raw OpenGL ES 3.2 compute via Python `ctypes` — no frameworks, no wrappers, no NumPy on the GPU path. Just a phone (Mali GPU), Termux, and ~500 lines of Python.

## Headline numbers

| Grid | Steps/s | Cell updates/s | Notes |
|---|---|---|---|
| 256×256 | 1269 (with per-frame I/O) | ~0.08×10⁹ | full pipeline incl. PNG dumps |
| 512×512 | 411 (wall clock) | 0.11×10⁹ | numpy verification inside the loop |
| 512×512 | 7639 | **2.0×10⁹** | pure GPU queue, single `finish` |
| 1024×1024 | 4162 | **4.36×10⁹** | sustained over 20 000 steps (4.8 s run) |

CPU reference (vectorized NumPy, same device): 144×10⁶ updates/s — the GPU outpaces the CPU by **~14×** on 512² (and far more on 1024²).

Every result was **verified against an independent NumPy implementation**: max deviation ~8·10⁻⁷ over 500 steps.

## The 128 KB finding

On this Mali driver, a fragment shader can read only the **first ~128 KB of an SSBO** bound via `bind_buf_range`. Anything past that reads back as garbage/zeros — which made every "render the buffer to a texture and read pixels" verification silently wrong for large buffers.

How it was pinned down (in one night, 97 numbered traps):

1. GPU compute matched theory (2.98e-08 first step, ~1e-07 at step 500) — the solver was never the bug.
2. Buffer visualization through a fragment shader produced empty/half-empty frames with no error.
3. Bisecting the buffer: a test pattern written to the upper half was invisible to the FS; the lower half read back exactly half-width. Two complementary patterns (`patV` / `patV2`) reproduced it.
4. Bypass: map the SSBO to CPU memory (`map_range`) — full contents readable every time.

**Lesson: the machine was fine; the speedometer was broken.**

## What's in the repo

- `pipe_live6..14.py` — the full investigation trail, each script a runnable step
- `live*.log` — raw logs of every run
- `final_100..500.png` — real GPU-diffused wave frames, each cross-checked against NumPy
- `staging/phone1/.../инфо/журнал_1230.md` — the trap journal: 97 numbered pitfalls, each with hypothesis → test → verdict

## Reproduce

```bash
# Termux on-device
python pipe_live14.py   # 512²: 2.0×10⁹ updates/s, final check vs numpy
python pipe_live15.py   # 1024²: 4.36×10⁹ updates/s sustained
```

## Next

- CPU numbers for 1024² (long NumPy reference run)
- fs2 pipeline for full-size R32F frame reads (the 128 KB workaround done properly)
- new physics: wave sources, obstacles, frequency sweep — now unblocked by the reliable read-back path

## Other projects in this repo

See [PROJECTS.md](PROJECTS.md): the Darwin Protocol universe (genome -> expression, quorum, sha256 ledger), Krakozyabr world, the Ancient Rus text RPG, and the Terra predator-prey coevolution.
