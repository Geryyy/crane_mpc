# Load-off window on the tick grid (written before the fix, 2026-12-26)

Registered definition: the load-off window is the half-open interval [t_lo - 0.05 s, t_lo + 0.05 s).

Tick length verified on traces (`relseq/runs/after/mech_rs/*.npz`, log stamps): 0.01 s (float32 stamps differ by
0.00999 or 0.01). t_lo is a tick time, so both window ends are ticks: t_lo - 0.05 is the row at offset -5 (inside),
t_lo + 0.05 is the row at offset +5 (outside).

Intended window: rows at integer offsets -5 .. +4 from the load-off row = **10 rows**, in every slot.
Today's float search gives 9 rows (-4 .. +4), 10 or 11 rows (-5 .. +5) depending on the slot, so neither common
count matches the registered definition.

Fix: `sequence.budget` indexes the load-off window by integer offset (load-off row = the log row nearest t_lo).
Only `e_td` and `e_lidar` read this window. All other windows keep their float search. Registered verdicts stay frozen;
rescored numbers are reported next to the registered ones.
