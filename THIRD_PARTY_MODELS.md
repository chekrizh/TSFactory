# Pretrained models and their licences

TSFactory's zero run tries these pretrained (foundation) models. Their weights are downloaded from Hugging Face on
first use and come under the licence of each model, not TSFactory's. The licence is also the `license` field of
`src/tsfactory/recipe/zero_models.yaml`, which is what TSFactory checks.

| Model | Default weights | Licence of the weights |
| --- | --- | --- |
| Chronos-2 | amazon/chronos-2 | Apache-2.0 |
| TimesFM-2.5 | google/timesfm-2.5-200m-pytorch | Apache-2.0 |
| TimesFM-3 | google/timesfm-3.0-pytorch | TimesFM Non-Commercial License v1 |
| TiRex-2 | NX-AI/TiRex-2 | Apache-2.0 |
| T0 | theforecastingcompany/t0-gamma | Apache-2.0 |
| PatchTST-FM | ibm-granite/granite-timeseries-patchtst-fm-r1 | Apache-2.0 |

Models whose weights are not under a permissive licence (here TimesFM-3) are off by default: the zero run skips
them and forecast.py refuses them. `tsf train --allow-noncommercial` turns them on for one task (stored in the task's
`licenses.yaml`). A forecast made with such weights may carry their restriction (e.g. no commercial use), and
RESULT.md says when the champion uses them.

Other weights a recipe can name (another hub id, TiRex v1 under the NXAI Community License, ...) are not checked:
read the model card before using them. The statistical, tree and neural families are library code (Darts,
statsforecast, LightGBM, PyTorch, ...) under open-source licences, with no pretrained weights.
