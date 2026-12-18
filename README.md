# StepJEPA replication (19M, ProntoQA)

A small, independent rebuild of [StepJEPA](https://arxiv.org/abs/2611.40377) from the paper, to check one result:
a 19M model trained from scratch on ProntoQA reaches **98.6%** with the JEPA loss and about **50%** without it.

**Result so far:** run 1 (seed 0) reaches **98.1%** test accuracy (paper: 98.6% ± 2.5). It jumps from guessing to 96.5% at epoch 18. The control run without JEPA is next. See [results.md](results.md).

## Blog

- [Rebuilding StepJEPA: My Notes](https://alfinjohnson.github.io/blog/jepa/stepjepa-replication.html): the lab notebook for this code. Every run, problem and result.
- [StepJEPA: My Notes](https://alfinjohnson.github.io/blog/jepa/stepjepa.html): how StepJEPA works, explained simply.

- `model.py`: the model (one transformer, four roles: encode, predict, decode, read out)
- `train.py`: training and step-by-step inference
- `report.py`: summarises all runs into `results.md`
- `NOTES.md`: every setting, where it comes from, and what we had to guess

## Run

```bash
uv sync
# data: see "Data" below
uv run python train.py --name seed0                 # StepJEPA (about 5.5 hours on an M4 Pro)
uv run python train.py --name nojepa0 --lam_j 0     # control without the JEPA loss
uv run python train.py --name seed0 --resume 1      # continue a stopped run
uv run python report.py
```

Each run writes `runs/<name>/meta.json` (settings, code version, data checksums), `log.jsonl` (training scores every
10 steps, validation every epoch, final test), `best.pt` and `last.pt`.

## Data

```bash
git clone https://github.com/asaparov/prontoqa external/prontoqa
cd external/prontoqa && git checkout f0145b867b3c106285ec9ea1941a3f6eb7c6162d
python run_experiment.py --model-name json --model-size dummy --ordering random --num-trials 10000 \
  --few-shot-examples 0 --ontology fictional --min-hops 5 --max-hops 5 --hops-skip 1
cp 5hop_0shot_random.json ../../data/ && cd ../.. && python external/coconut/prontoqa.py
```
(`external/coconut/prontoqa.py` is Coconut's `preprocessing/prontoqa.py`.) Our file had md5
`2f55e753a8c22d6152f007a531c924ec`.

## License

MIT, see [LICENSE](LICENSE). The puzzle data in `data/` was made with the [ProntoQA generator](https://github.com/asaparov/prontoqa) and [Coconut's recipe](https://github.com/facebookresearch/coconut); credit to their authors.
