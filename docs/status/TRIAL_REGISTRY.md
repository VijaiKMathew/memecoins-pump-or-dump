# Trial registry (append-only)
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


Every `qaggle.registry.record_trial` call appends one row here and one line to
`docs/status/trials.jsonl`. Failures are recorded too: the deflated check is only
meaningful when `n_trials` is the true number of attempts.

| utc | name | config_hash | metrics | notes | artifacts |
|---|---|---|---|---|---|
| 2026-10-28T18:15:08+00:00 | exp003 | `214789b95ca7f6ac851d358c7678ef1df93afe6fd9f16f6e5fbed987648e6a41` | `{"lb": -3.647, "wf_sum": -8.91}` | recorded 2026-10-28 during spec suite integration |  |
| 2026-10-28T18:15:09+00:00 | exp004 | `27ee59c251f815fb6e11dd6822536f47c0717e6b3817920098478a9131b927a4` | `{"wf_sum": -20.18}` | recorded 2026-10-28 during spec suite integration |  |
| 2026-10-28T18:15:09+00:00 | exp004-q | `4145569130592b5b443e2c70497f4c2f82ba5809c9823f5696632ea4b169a64b` | `{"wf_sum": -30.69}` | recorded 2026-10-28 during spec suite integration |  |
| 2026-10-28T18:15:09+00:00 | cascade | `ab3a53f89a8b0609ecc797ab25c196fc6228fe846a4e18193b5cb219238ccc67` | `{"wf_sum": -14.9}` | recorded 2026-10-28 during spec suite integration |  |
| 2026-10-28T18:15:09+00:00 | starter1 | `166f94162cbdc3ca3f7b625ceefd3761cf81f21437ee7cf706f05b3c3fc191dc` | `{"wf_sum": -4.4}` | recorded 2026-10-28 during spec suite integration |  |
| 2026-10-28T18:15:09+00:00 | starter2 | `265d9ac3e39ad95fea62ebac8f3bc4ac89e0c159b44cda8a60c4dfc7726b995a` | `{"live_lb": -6.21, "wf_sum": 19.0}` | recorded 2026-10-28 during spec suite integration |  |
| 2026-10-28T18:15:09+00:00 | full-breadth-engine | `9957ba4fab1266c4f43390f6f9262cd75485b5ef10706f03b0652c86fe2a0f63` | `{"wf_sum": -11.69}` | recorded 2026-10-28 during spec suite integration |  |
| 2026-10-28T18:15:09+00:00 | full-breadth-engine-m25 | `64f9246439e7e76c04eacf06d9b47a3e82c396548e5b6faa3556f252d573234b` | `{"wf_sum": -2.69}` | recorded 2026-10-28 during spec suite integration |  |
| 2026-10-29T07:01:48+00:00 | budget1-tp5-prefix | `4801db83e7db285b268a36a61def5683cdeae555c338cae776cc8c10ce6d502b` | `{"precision": 0.232, "wf_earlier28": -7.01, "wf_recent28": 8.38}` | window sign flips; not promotable |  |
| 2026-10-29T07:01:48+00:00 | budget1-tp5-liverep | `c383b6de7b8348ef447402a77f916c900323822d9baaaeeecdcd784623c8b5f1` | `{"lcb": -17.06, "pbo": 0.8, "wf_earlier28": 8.05, "wf_recent28": -6.74}` | live reputation flips sign the other way; not promotable |  |
| 2026-10-29T07:01:48+00:00 | engine-cumrep-margin | `69499fef8d5803bd6c24961d52d8dbb965efd5664bd0711a1be2d03b94dc70ba` | `{"wf14": -23.36}` |  |  |
