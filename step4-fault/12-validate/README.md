# 12 — Validation data

NPU bit flips vs. NumPy model of the same flip. bf16 in / f32 out, 512x512x512, 32x32 tiles, seed 1726250518.

## compare.py (enable = 0 vs AMD)

```
sha256 AMD : 9aa5f586b9825e6b
sha256 mine: 9aa5f586b9825e6b
differing elements: 0 / 262144
max |mine - numpy|: 0.002197
BIT-IDENTICAL
```

## validate.py

```
site  call  elem bit  flipped           npu model  result
a     2509   256  15  A[296,416]         32    32  PASS  (positions+values match)
a     3985   969  14  A[509,49]          32    32  PASS  (positions+values match)
a      263   193   7  A[36,241]          32    32  PASS  (positions+values match)
a      817   183   3  A[102,47]          32    32  PASS  (positions+values match)
b     2383   358  15  B[489,142]         32    32  PASS  (positions+values match)
b     1977   236  14  B[291,380]         32    32  PASS  (positions+values match)
b     3897   686   7  B[307,118]         32    32  PASS  (positions+values match)
b     2720   117   3  B[5,333]           32    32  PASS  (positions+values match)
c      655   917  31  C[93,261]           1     1  PASS  (bit-exact)
c     1295   878  30  C[187,26]           1     1  PASS  (bit-exact)
c     3231     2  23  C[384,290]          1     1  PASS  (bit-exact)
c     1951   554  10  C[242,298]          1     1  PASS  (bit-exact)

12/12 faults match the NumPy model
VALIDATED
```