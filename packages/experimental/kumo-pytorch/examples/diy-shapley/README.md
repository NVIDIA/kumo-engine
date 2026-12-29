# Shapley values you build yourself

This example explains a trained model's predictions with Shapley values that it computes
itself, in about 40 lines of notebook code. It doesn't use an explainer from kumo-pytorch.
The one thing it needs from the package is `Task.perturb`, which rebuilds a sample from
edited source rows. Deleting a purchase therefore changes everything that purchase fed:
the all-time purchase count, the 14-day window, and the 16-event limit. Masking the batch
tensors would leave those unchanged.

The data is synthetic, with a planted answer: a user buys again only because of their
`games` purchases in the last 14 days. Purchases of other categories, the amount, and a
randomly assigned `segment` have no effect. The notebook makes purchases, groups of
purchases, and the `segment` cell into players, then computes exact Shapley values by
enumerating coalitions, and estimates them by sampling player orders. It checks the
results against the planted answer and against a counting model whose Shapley values are
known exactly. It runs on the in-memory engine in a few seconds on a laptop CPU.

## Running it

See [running the examples](../README.md#running-them) for what to install. Then open
`walkthrough.ipynb` from this folder, or run it headless from
`packages/experimental/kumo-pytorch` with the test environment active:

```bash
python -m pytest -m notebook -k diy-shapley
```

## Files

- [`walkthrough.ipynb`](walkthrough.ipynb) is the notebook, including the Shapley code.
- [`shop_model.py`](shop_model.py) has the synthetic data with its planted rule, the
  contract, the model, and small helpers the notebook uses.

The notebook writes these, and they're committed so you can read them without running it:

- [`contract.json`](contract.json) is the contract, as the task's artifact stores it.
- [`shapley_values.json`](shapley_values.json) holds one user's Shapley values and the
  per-category summary over 100 users, rounded to two decimals.
