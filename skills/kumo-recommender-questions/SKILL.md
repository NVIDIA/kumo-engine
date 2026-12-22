---
name: kumo-recommender-questions
description: Answer the business questions stakeholders ask about a trained Kumo recommender (ranking or link prediction) with checks instead of anecdotes. Is the list personalized? Is it repeating favorites or finding new products? What supports this product for this customer? Does the list fit the shopping situation? Where is the evidence strong or weak? Why this product instead of another? Did the model learn the pattern we expected? Each question becomes a comparison against simple rules on the same customers, with a verdict rule written before looking and a statement of what can and cannot be claimed. Analysis of an existing model; it never starts a fit, and rescoring needs the user's approval.
---

# Kumo recommender: business questions

Use this skill when someone asks what a trained ranking model (`PREDICT LIST_DISTINCT(...) RANK TOP K
FOR EACH ...`) is doing for the business: "is everyone getting the same bestsellers?", "why are we
emailing people things they already buy?", "why is she getting this accessory?", "why this and not
that?", "did it pick up the pattern we expected?". For reading gradient attribution, cohorts or
sampled subgraphs as such, use `kumo-model-explanations/SKILL.md`; this skill uses those artifacts
as one input among several.

## Establish the model, the population and the data

- Reuse the user's task, model, graph and run. Do not restart training intake and never start a fit.
- Name the entity (customer), the item (product), the event table that links them (purchases), its
  time column, the horizon `H` and `K` from the query.
- Get ranked lists for a fixed population at one or more cutoffs: batch predictions from the
  frozen model with `num_classes_to_return` at least `K` (see
  `kumoai-reference/references/task_journeys.md`). If the user has none, scoring is new inference:
  say what it runs and ask first.
- Read events before each cutoff to build rules, groups and labels, and events in `[cutoff,
  cutoff + H)` only as outcomes. Nothing after a cutoff may shape a list, a rule or a group.
- Retained explanations (gradient scores, sampled subgraphs) feed Questions 1 and 4. Read them
  through `kumo-model-explanations`; they cover the processed test subset, not the batch lists.

## The method every question shares

Read [the methods reference](references/methods.md) before computing anything. In short:

- **Simple rules as the comparison.** Popularity, personal frequency, random lists and a rule built
  for the situation, all from pre-cutoff events. Business questions are relative: "personalized"
  means more than a favorites list; "useful" means better than what the team would do without a model.
- **Same customers, cutoffs and outcomes** for the model and every rule.
- **Paired customer bootstrap** for every model-minus-rule difference, keeping a customer's cutoffs
  together.
- **A verdict rule written before looking**: supported, unsupported or inconclusive (for some
  questions, partly). State it in the reply before the numbers.
- **Removal tests for explanations.** Remove the evidence an explanation points to, rescore the
  frozen model, and compare with removing the newest events first and random events.
- **Results belong to one trained model.** Two retrains with the same accuracy can learn different
  things. Say which run, and do not carry an explanation over to a retrain.

## Pick the question

Each row links to its section in [the questions reference](references/questions.md).

| Question | Needs | Main comparison |
|---|---|---|
| [1. What does the model respond to overall?](references/questions.md#1-what-does-the-model-respond-to-overall) | Gradient scores | Columns known to be noise, a second run |
| [2. Is the list personalized?](references/questions.md#2-is-the-list-personalized) | Lists, events | Popularity, personal frequency, random |
| [3. Repeating favorites or finding new products?](references/questions.md#3-repeating-favorites-or-finding-new-products) | Lists, events | Same rules, split into repeat and new |
| [4. What supports this product for this customer?](references/questions.md#4-what-supports-this-product-for-this-customer) | Sampled subgraphs, events | Newest-event rule, chance, removal |
| [5. Does the list fit the shopping situation?](references/questions.md#5-does-the-list-fit-the-shopping-situation) | Lists, events, items | A rule built for the situation |
| [6. Where is the evidence strong or weak?](references/questions.md#6-where-is-the-evidence-strong-or-weak) | Results of 2 to 5 by group | Best simple rule per group |
| [7. Why this product instead of another?](references/questions.md#7-why-this-product-instead-of-another) | Rescoring (approval) | Newest-first and random removal |
| [8. Did the model learn the expected pattern?](references/questions.md#8-did-the-model-learn-the-expected-pattern) | Rescoring (approval), embeddings | Several lines, each with a baseline |

Questions 7 and 8 use research methods (counterfactual removal, a sparse decomposition of the
score). They are not part of Kumo Engine's explanation API. Label them as research, and never
present their output as a Kumo explanation.

## Return

For each question answered, in this order:

1. The business question and the verdict rule, as written before the numbers.
2. What was checked: model run, population, cutoffs, horizon, comparisons, and the files or
   tables read.
3. The numbers, each difference with its paired 95% interval and the number of customers.
4. The verdict, then **You can say** (a sentence a stakeholder can repeat) and **You cannot say**
   (the tempting claims the evidence does not support).
5. Limits: one trained model; model behavior is not the effect of showing recommendations on
   sales; a synthetic answer key does not transfer to real data.

Put the analysis code in the reply. Expect unsupported verdicts: a simple rule beating the model
for a group, or explanations no better than "the newest purchase", is what these checks are for.
