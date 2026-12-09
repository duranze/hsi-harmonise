# Research-space manifest

This directory registers the project on a [HyperData](https://hyperdata.test.dp.tech/)
research space: the research design (steps × sensor pairs, one primary metric per cell),
the fixed splits, and one node per experiment with its metrics, figures, code and
conclusion. Only derived artefacts are registered; no imagery is uploaded.

| File | What it is |
|---|---|
| `hyperdata.project.yaml` | The manifest read by `hd research apply`: question, success criteria, steps, sensor pairs, metrics, cells, splits |
| `prep.py` | Collects what the nodes attach (metrics, figures, pair lists, splits, code copies) from `out/` and `docs/` into this directory |
| `register.sh`, `pairs-nodes.sh` | One `hd research node add` / `node done` per experiment; safe to re-run |
| `carried/` | Densification metrics and the `block-folds-v1` split from the earlier design, registered unchanged |

```bash
python research/prep.py --ladder out/groningen     # after run_ladder.py, run_fm_ladder.py, find_pairs.py
HD=hd bash research/register.sh all                # needs a logged-in hd; or: apply | pairs | ladder | represent | densify | plan
hd research status
```

Step and sensor-pair ids and metric keys cannot be renamed or removed once applied, and a
registered split is immutable. A sensor pair is added to the manifest only when there is
something to register for it. Node texts are in Chinese, the working language of the
project space.
