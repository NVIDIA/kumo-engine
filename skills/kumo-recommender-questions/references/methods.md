# Methods for recommender business questions

Shared by every question in [questions.md](questions.md). Names used below: `events` has
`customer_id`, `item_id`, `ts`; `lists` has `customer_id`, `cutoff`, `item_id`, `rank` (1 is best);
`H` is the horizon and `K` the list length.

## Population, cutoffs and outcomes

- Fix one population and score it at one or more cutoffs with the frozen model. Do not compare
  methods on different customers.
- Outcomes are the distinct items a customer has events for in `[cutoff, cutoff + H)`. A
  customer-cutoff with no outcome contributes nothing to recall: report how many there are.
- Recall@K = share of a customer's outcome items in the top K. Hit rate of a slot type = share of
  those slots bought in the window.
- Repeat item: the customer has an event for it before the cutoff. New: no such event.
- Choose rule settings (history windows, slot counts) on an earlier validation cutoff, not on the
  cutoffs you report.

## Simple rules

All built from events before the cutoff only.

- **Popularity:** items ranked by distinct customers in the 90 days before the cutoff; the same
  list for everyone. A regional or segment variant ranks within the customer's segment.
- **Personal frequency:** the customer's own most frequent items (window chosen on validation),
  topped up with popular items when short. Fully personal at no modeling cost: the honest bar.
- **Random:** K distinct items drawn uniformly from the eligible catalog (fixed seed). As varied as
  possible and useless, which shows that variety alone is not personalization.
- **Situation rule** (Question 5): for a customer in the situation (for example, a starter bought
  in the last 14 days), rank items by how many other customers bought them within 14 days after the
  same trigger item, before the cutoff; skip items already bought since the trigger; take up to S
  slots (S chosen on validation) and fill the rest from personal frequency.

```python
def popularity(events, cutoff, k, days=90):
    window = events[(events.ts < cutoff) & (events.ts >= cutoff - pd.Timedelta(days=days))]
    return window.groupby('item_id').customer_id.nunique().nlargest(k).index.tolist()

def personal_frequency(events, customer, cutoff, k, fill):
    own = events[(events.customer_id == customer) & (events.ts < cutoff)]
    top = own.item_id.value_counts().index.tolist()[:k]
    return top + [i for i in fill if i not in top][:k - len(top)]
```

## Paired customer bootstrap

Every model-minus-rule difference is paired on the same customer-cutoffs, and resampling is by
customer so a customer's cutoffs stay together.

```python
def paired_interval(diff, repeats=500, seed=42):
    """diff: Series of model-minus-rule values indexed by (customer_id, cutoff)."""
    diff = diff.dropna()
    g = diff.groupby(level='customer_id').agg(['sum', 'count'])
    idx = np.random.default_rng(seed).integers(0, len(g), size=(repeats, len(g)))
    boot = g['sum'].to_numpy()[idx].sum(1) / g['count'].to_numpy()[idx].sum(1)
    return diff.mean(), *np.quantile(boot, [0.025, 0.975]), len(g)
```

Above 0: model ahead. Below 0: rule ahead. Crossing 0: the data cannot tell them apart.
For a rate (how often the top-scored event is the trigger) use a Wilson interval; to compare two
rules on the same examples use an exact McNemar test (a binomial test on the discordant pairs).

## Rescoring with copies

Questions 4 (deletion check), 7 and 8 need the frozen model's scores with some of a customer's
events removed. This is new inference: say how many rows it scores and ask before running it. It
never needs a fit.

**Approach.** For each removal set, add a copy of the customer: an entity row with a new ID and the
same attributes, plus the customer's events up to the cutoff minus the removed ones, with new event
IDs. Score all copies at the cutoff in one `trainer.predict` call (no `output_config`, so results
stay local) with `num_classes_to_return` up to 500 (`kumoai-reference/references/kumo_finetuning_sdk.md`
§9). Copy at least the latest `2 × n` events when up to `n` can be removed, because older events
slide into the sampled neighbourhood when recent ones go.

- The copies must be visible to the graph at prediction time without changing the user's tables:
  stage them in a scratch location the user approves and build the prediction snapshot from the
  original source plus that location. If the graph's sources cannot take extra rows that way, say
  so and stop rather than writing into a source table.
- **Check before using any result:** a copy with nothing removed must reproduce the original
  customer's list (same top K, scores within rounding). If it does not, the model treats copies
  differently (for example through an entity ID embedding) and the results are invalid.
- A tracked item missing from a copy's returned list scores at most that copy's lowest returned
  score. A fact "item A ranks above item B" then flips for certain when A is missing and B is
  present; count it as unknown when both are missing, and report how many unknowns there were.
- Scored once per removal set: the empty set, every single event, every pair (for the exact
  smallest set), newest-first and random prefixes, then the ACCENT order's prefixes (which depend on
  the single-removal results, so they are a second batch).

The approach was checked on two RelBench link models with Kumo Engine 1.0.1 and a local file
source: copies with nothing removed reproduced every original top 5. Verify it on the user's run
with the check above; it is not a documented Kumo Engine feature.

**Counterfactual removal (ACCENT).** Tran, Ghazimatin and Saha Roy, SIGIR 2021
([arXiv 2105.05008](https://arxiv.org/abs/2105.05008)). For a fact with margin `m` (for example
`score(A) - score(B)`), each event's influence is its exact single-removal reduction of `m`. Remove
events in influence order; the additive estimate is the first prefix whose summed reductions cover
`m`; verify by rescoring and extend in the same order until the fact flips.

## Score decomposition (research)

For Questions 3 and 8, line C. Some Kumo link models score an item the customer has not interacted
with as customer vector · item vector plus a constant per customer. Export embeddings for the
population (`kumoai-reference/references/outputs.md`, *Requested embeddings*); inspect `TYPE` and
`ID` before calling rows customers or items.

**Check before decomposing:** for never-bought items in the batch lists, `score - u·v` must be
constant within each customer (up to rounding). Report the share of scores that match. If it does
not hold, do not decompose: the ranking does not come from `u·v`.

Then train a small sparse autoencoder shared by both sides (64 features, 4 active per vector) with
a loss that also asks the sparse codes' dot product to reproduce the centred scores, over several
seeds. Name each feature afterwards by its correlation with customer facts built from pre-cutoff
events, and by where its item weight sits. Report the centred R² of the reconstruction and say
that items the customer already bought are scored another way and are not decomposed.

```python
def train_sae(U, V, m=64, k=4, steps=3000, seed=0, lr=3e-3):
    torch.manual_seed(seed); U, V = torch.tensor(U), torch.tensor(V)
    T = U @ V.T; Tc = T - T.mean(1, keepdim=True)
    D = torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(U.shape[1], m), dim=0))
    E = torch.nn.Parameter(D.detach().T.clone()); b = torch.nn.Parameter(torch.zeros(m))
    def code(x):
        z = torch.relu(x @ E.T + b); v, i = z.topk(k, dim=-1)
        return torch.zeros_like(z).scatter(-1, i, v)
    opt = torch.optim.Adam([D, E, b], lr=lr)
    for _ in range(steps):
        Dn = D / D.norm(dim=0, keepdim=True); zu, zv = code(U), code(V)
        P = zu @ zv.T
        loss = (((zu @ Dn.T - U) ** 2).sum(1).mean() / U.var(0).sum()
                + ((zv @ Dn.T - V) ** 2).sum(1).mean() / V.var(0).sum()
                + ((P - P.mean(1, keepdim=True) - Tc) ** 2).mean() / Tc.var())
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return code(U).numpy(), code(V).numpy()
```

Restrict a "this feature puts its weight on category X" test to categories that are a small part of
the catalog: a category that is most of the catalog passes trivially.

## Results belong to one model

Retraining can give a different model even with the same data, settings and seed: two retrains of
one synthetic example on the same GPU type, with every setting and the seed fixed, did. Two models
with the same test metric can answer Questions 4, 7 and 8 differently. Report the run, and rerun
the checks after a retrain before reusing an answer.
