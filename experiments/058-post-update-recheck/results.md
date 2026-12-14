# 058-post-update-recheck — rig check after the system update (kernel 7.3.8, NVIDIA 620.85.02): L5's step is **10.86 s against rig `055`'s 10.88 s (0.998×)**, 48.3 k tok/s, 3.86 GiB, the same loss → throughput numbers carry over

One 6-step DDP smoke (3.2 M tokens) of the L5 preset, the L5 arm of rig `055` repeated by hand
on 2026-12-14 09:12–09:15, 19 min after the reboot, GPUs otherwise idle. 4 × RTX 3060, DDP,
micro-batch 4, batch 524,288 tokens, seed 0, code at `219fe9b`; command in `config.yaml`, logs
in `L5/`. Wall-clock 2.2 min (half of it the final full held-out eval).

**Bears on:** no hypothesis; **silent on all**. It is the re-check `06 §7` asks for after a
driver change, before any new throughput number is trusted.

## Environment

| | before (through rig `057`) | now |
|---|---|---|
| kernel | 7.2.5-200.fc44 | **7.3.8-200.fc44** (`uname -r`) |
| NVIDIA driver (akmod) | 615.71.09 | **620.85.02** (`nvidia-smi`; `modinfo -F version nvidia` agrees) |
| torch | 2.13.0+cu130 | unchanged; CUDA available, 4 devices |
| cards | 4 × RTX 3060 | 4 × RTX 3060, all visible, 9–17 MiB used at idle |

## Numbers

Median over steps 2–6 (`step_s` from `log.jsonl`); step 1 carries warm-up.

| | rig `055` L5 (2026-12-07) | rig `058` L5 | ratio / Δ |
|---|---|---|---|
| step time, median | 10.882 s | **10.862 s** | 0.998× (−0.020 s) |
| step time, steps 2–6 | 10.893, 10.849, 10.844, 10.978, 10.882 | 10.876, 10.833, 10.831, 10.947, 10.862 | each 0.011–0.031 s lower |
| throughput | 48.18 k tok/s | 48.27 k tok/s | +0.18 % |
| peak memory per GPU | 3.861 GiB | 3.861 GiB | identical |
| held-out loss after 6 steps (5606 windows) | 8.415978 | 8.415973 | −0.000006; not a result |
| last-step main loss | 8.493014 | 8.493014 | identical to six decimals |
| full held-out eval | 60.1 s | 60.0 s | |

The 0.2 % difference is inside the spread of five steps within either rig (1.2 %), so it is
read as "unchanged", not as a gain.

**Thermal.** `n_thermal` is logged every tenth record and was not sampled in six steps. A
25 s full-load probe on all four cards afterwards read 58–66 °C, SM clocks 1920–1965 MHz,
`sw_thermal_slowdown` and `hw_thermal_slowdown` *Not Active* on every card, all slowdown
counters 0 µs; `sw_power_cap` active on GPU 0 only (the power cap, which a healthy card hits).

**New in this driver.** `nvidia-smi` renames `clocks_throttle_reasons` to
`clocks_event_reasons` (the old name is still accepted, so the trainer's query works
unchanged) and reports a bit the old driver did not: **`reliability` (0x400), active on all
four cards under load** and clear at idle. It is outside the trainer's thermal mask (0x20 |
0x40) and its power-cap bit (0x4), so `n_thermal` and `n_throttled` keep their meaning. What
the bit signifies is not known here; the step time says it does not lower the clocks. Opened
as **I55**.

**Not measured:** a soak (rigs `029`/`030` ran one after the September driver change); the
recurrent rungs' and the 8 k configs' step times; the microbenchmarks in
`sim/scenarios/local_3060.yaml`, which still cite results taken on driver 615.71 and earlier.

## Interpretation

After the update to kernel 7.3.8 and NVIDIA driver 620.85.02 the L5 preset trains at 10.86 s
a step and 48.3 k tok/s on four cards, against 10.88 s and 48.2 k tok/s a week earlier on
driver 615.71.09, with the same peak memory and a held-out loss after six steps that agrees
to five decimals. The per-rung throughput tables and the wall-clock estimates built on them
therefore stand for DDP training on the new driver; nothing here re-measures the
microbenchmarks or S0. No thermal slowdown was seen. The one new observation is the driver's
`reliability` clock-event bit, active under load on every card with no visible effect on
speed (I55). One run, six steps, one seed.
