# 13 — Damage map data

Every bit position flipped at A/B input (bf16, bits 0–15) and C result (f32, bits 0–31), 3 fixed locations per bit, 192 runs, same binary as the clean run. Per-flip data in `damage_map.csv`, chart in `damage_map.png`.

```
site field     flips no change nan/inf median max_rel outputs hit
a    sign          3         0       0        0.00916          32
a    exponent     24         0       1         0.0137          32
a    mantissa     21         0       0       0.000222          32
b    sign          3         0       0         0.0116          32
b    exponent     24         0       0          0.773          32
b    mantissa     21         0       0       0.000237          32
c    sign          3         0       0              2           1
c    exponent     24         0       0              9           1
c    mantissa     69         0       0       0.000227           1
```

## Timing (time_fault.py, 50 runs after 4 warmup)

```
AMD original
NPU time     (avg/min/max us): 5321.3 / 4506.6 / 6821.3
End-to-end   (avg/min/max us): 6466.6 / 5649.7 / 8033.2

mine, enable=0
NPU time     (avg/min/max us): 5170.9 / 4330.7 / 7216.2
End-to-end   (avg/min/max us): 6255.4 / 4734.4 / 8338.9

mine, enable=1 (c, call 15, elem 0, bit 30)
NPU time     (avg/min/max us): 5503.9 / 4542.9 / 7554.0
End-to-end   (avg/min/max us): 6591.4 / 5039.6 / 8694.7
```

Sweep (damage_map.py): 192 runs in 1.444 s, avg 7.05 ms/run (includes host-side diff).