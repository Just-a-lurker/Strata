# RAM look-ahead A/B on the RTX 3070 (2026-12-02)

Machine: RTX 3070 8 GB (sm_86, PCIe 4.0 x16, 26.7 GB/s measured), Ryzen 5 5500X3D (6 cores, AVX2, 5 pool workers),
32 GB DDR4-3200, Samsung PM9A1 NVMe. Windows 11, driver 610.88. Background: desktop, Chrome, Steam, Discord, Wallpaper
Engine running (GPU about 32% busy, about 1 GB of VRAM in use before Strata); other CUDA programs stopped.

Model: Qwen3.8-Flash-Next Coder IQ1_M (12,288 experts, top-10), one `strata launch` config (100K context, --kv int8,
--kv-resident 32768, --vram-reserve-mib 512, STRATA_RESIDENT_HEADROOM_GIB=1, vision on the CPU, drafting off).
Tool: bench_ram_lookahead.py in this folder (its two paths at the top are this PC's; terminal/tools/ab_engine.py's prompts: 3 short chats + one 6000-word prompt, greedy,
256 new tokens), the server restarted per arm, the arm order alternating, 3 rounds. Free RAM at start 22-23 GiB.

| Arm | Engine | Switches | Chat decode tok/s (median of 3 rounds, range) | Long-prompt decode | Long prompt read tok/s | Hit rate | GPU over PCIe |
|---|---|---|---|---|---|---|---|
| rel | release 0.1.67 | (none) | 15.9 (14.0-16.0) | 14.8 | 1058 | 26.1% | - |
| rel_l3 | release | STRATA_L3_PF=1 | 12.1 (11.8-14.1) | 12.0 | 979 | 26.6% | - |
| rel_pin | release | STRATA_PARTIAL_PIN=1 | 16.0 (15.0-16.5) | 15.0 | 965 | 30.0% | 13.6% |
| new | ram-lookahead build | (none) | 14.9 (14.3-14.9) | 13.7 | 1160 | 26.9% | - |
| ring | ram-lookahead build | PARTIAL_PIN=1, FS_RING=16 (top 4) | 16.0 (15.0-17.5) | 14.5 | 1173 | 48.5% | 4.2% |
| ring8 | ram-lookahead build | PARTIAL_PIN=1, FS_RING=32, FS_RING_TOP=8 | 16.7 (14.2-17.2) | 16.3 | 1205 | 53.6% | 3.9% |
| all | ram-lookahead build | PARTIAL_PIN=1, FS_RING=16, L3_PF=1 | 15.7 (15.3-15.9) | 13.5 | 1316 | 50.9% | 6.4% |

Same binary (ring vs new): chat +7.4% (top 4), +12.1% (top 8); long-prompt decode +5.8%, +19.0%.
Against the release engine (rel): ring8 chat +5.0%, long-prompt decode +10.1%. The ram-lookahead build without any
switch is 6% slower than the release on decode and 10% faster on the long prompt. The only committed engine change
between the release commit (4da72cca0) and this tree is Inkling code, and the ring code is inert without its switch,
so the candidates are the compiler (CUDA 13.0.2 and MSVC 14.44 here), the sm_86-only build, or noise. The ring is
judged against `new`.

Matched rounds (each round starts the arms minutes apart, order alternating):

| Comparison | Chat decode won | Long-prompt decode won |
|---|---|---|
| ring vs new | 3 of 3 | 3 of 3 |
| ring8 vs new | 2 of 3 | 3 of 3 |
| ring8 vs rel | 2 of 3 | 2 of 3 |
| rel_pin vs rel | 3 of 3 (by 0.1-1.0 tok/s) | 2 of 3 |
| rel_l3 vs rel | 0 of 3 | 0 of 3 |

VRAM: 4 of the 12 starts with STRATA_PARTIAL_PIN=1 ended with "0 MiB of VRAM free with everything loaded" (rel_pin r0,
ring r2, ring8 r2, all r2; their expert caches 273-359 slots), none of the 9 starts without it. A ring arm that hung
before READY in an earlier check had 0 MiB of VRAM and 1.2 GiB of Windows commit free. Two later starts (the desktop
holding 1.3 GiB): --vram-reserve-mib 768, and 512 with STRATA_PARTIAL_PIN_GIB=8, both ended at 0 MiB free.

Output: the ring moves experts from the CPU to the GPU, which rounds differently (the engine's own cache note), so
replies are not bit-identical to the run without it; every ring reply read is coherent (unique-word ratio 0.55-0.81, no
stray characters), and the first chat reply is identical in all seven arms. The ring doubles the GPU's share of the
routed experts (27% -> 49-54%) while decode rises 7-12%: the next limit is elsewhere (STRATA_DECODE_TIMING=1 would show it).

Ring copies: 90,108 verified byte for byte on first use, 0 bad (STRATA_FS_VERIFY=1, a separate run). Ring use: top 4
served 68-69% of its copies (two rounds; 34% in one round with a full ring), top 8 57-60%. Predictor (STRATA_LOOKAHEAD_STATS,
nothing resident): next-layer top-10 recall 0.672; votes top 4 cover 32% of the misses at 86% precision, top 8 55% at 74%.

Limits: one machine, 3 rounds; the expert cache size varies per start (273-458 slots, from the free VRAM at start),
which moves the hit rate; reply texts differ between arms after the first chat (GPU and CPU round differently, and IQ
models are not reproducible run to run without STRATA_IQ_MT_MIN=1), so identity is not a correctness check here.
