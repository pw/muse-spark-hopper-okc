# Launch flags of the scored run (26e90520, 2026-11-17, 2.506x)

On top of the judge's own flags (TP8/EP8 on 8 x H200, DFlash with 8 draft tokens):

```
--swa-full-tokens-ratio 0.2
--enable-layernorm-sp
--prefill-decode-interval 16
--prefill-decode-interval-min-bs 20
```

and with two of the judge's flags dropped: `--enable-hierarchical-cache` and `--hicache-size`.

Why each one is there, and what it measured, is in README.md under "Launch flags".
