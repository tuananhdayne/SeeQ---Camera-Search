# OSNet-AIN architecture provenance

`osnet_ain.py` is the unmodified model implementation from
[Kaiyang Zhou's deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid/blob/f8cd150fdf77e8d9e1ed143b7f308c2c609ded50/torchreid/models/osnet_ain.py),
commit `f8cd150fdf77e8d9e1ed143b7f308c2c609ded50`.
Its original MIT license is retained in `LICENSE.torchreid`.
Source SHA-256: `a43b495866a4b1645cd134a30c3011592e8c6826ba4781955a135588cf46cd25`.

Only the architecture is imported by `osnet_reid.py`. The application always
constructs it with `pretrained=False`, then loads the checksum-pinned MSMT17
checkpoint using the existing loader. No upstream download helper is invoked.
This avoids requiring Torchreid's training/evaluation package and Cython extension
in the Windows and Docker inference runtime. The model names and state-dict keys
remain identical to the v3 Torchreid loader.

Keep this file unchanged when formatting/linting application code. Upgrade it
only with an explicit upstream revision change and a checkpoint compatibility test.
