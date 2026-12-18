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
| Chronos-3 | amazon/chronos-3-base | Apache-2.0 |
| Toto-2 | Datadog/Toto-2.0-1B | Apache-2.0 |
| iAmTime | anishsaha/iAmTime-base-forecast | Apache-2.0 |
| ci-proto | ContinuousIntelligence/ci-proto | ci-proto Code and Model Licence 1.0 |
| Timestral | mistralai/Timestral-209M | Modified MIT (Timestral) |
| Simons | abel-lab/Simons-178M | OpenMDW-1.1 |

The last six are not in Darts: `src/tsfactory/recipe/foundation_models.py` runs them through their own packages
(chronos-forecasting, toto-2, iamtime, continuousintelligence, timestral, simons-forecasting).
Simons' weights are under OpenMDW-1.1 (Linux Foundation): use, modify and distribute without restriction; its code is
Apache-2.0.

ci-proto's licence is Apache-2.0 with one addition (its section 10): free for research and commercial use, but a
product or service available outside your organisation that uses it must credit Continuous Intelligence publicly
and notify them once; purely internal use is exempt. TSFactory runs it by default.

Timestral's Modified MIT licence allows commercial use unless the user's company had more than $20 million of
global consolidated revenue in the preceding month; above that a commercial licence from Mistral AI is needed. So
TSFactory treats it as not permissive.

Models whose weights are not under a permissive licence (here TimesFM-3 and Timestral) are off by default: the zero run skips
them and forecast.py refuses them. `tsf train --allow-noncommercial` turns them on for one task (stored in the task's
`settings.yaml`). A forecast made with such weights may carry their restriction (e.g. no commercial use), and
RESULT.md says when the champion uses them.

Other weights a recipe can name (another hub id, TiRex v1 under the NXAI Community License, ...) are not checked:
read the model card before using them. The statistical, tree and neural families are library code (Darts,
statsforecast, LightGBM, PyTorch, ...) under open-source licences, with no pretrained weights.
