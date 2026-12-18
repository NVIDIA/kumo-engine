# Business questions about a Kumo recommender

Each section gives the question as a stakeholder asks it, what to establish, the checks, a verdict
rule to adapt and state before looking, and what the result lets you say. Methods, rules and code
are in [methods.md](methods.md). Customer groups used throughout: established (5 or more events in
the 90 days before the cutoff), limited (1 to 4), no recent history (none), plus customers excluded
from fitting but supplied with history, kept apart from customers with no history at all.

## 1. What does the model respond to overall?

"What is driving these recommendations? Is it using signup channel?"

- **Establish:** which input columns carry the model's sensitivity, and whether that ranking is a
  property of the problem or of one trained model.
- **Checks:** rank the retained gradient scores (`kumo-model-explanations`) as shares of the total.
  Label each column as expected signal, known noise, or unknown. With a second training run on the
  same data and settings, compare the two rankings (rank correlation, and which columns move).
- **Verdict rule:** as a screening step, supported if every expected-signal column outranks every
  known-noise column in every run. Without labels, the result is descriptive only: say so.
- **You can say:** which columns carry most of the sensitivity, over the processed test subset.
- **You cannot say:** that a high score means the column improves predictions, that a low score
  means the model ignores it, or that a time column's score means the model uses recency (much of it
  can be calendar sensitivity). Gradient scores are unsigned and aggregated; they are not drivers,
  probabilities or causal effects.

## 2. Is the list personalized?

"Is every customer getting the same bestsellers with their name on the email?"

- **Establish:** lists differ by customer, they are not one popular set, and the differences track
  the customer.
- **Checks:** 1 minus the mean Jaccard overlap between customers' top-K lists; share of slots that
  are in the popularity top-K; catalog coverage and Gini of exposure; how closely each list's
  category mix matches the customer's own history; Recall@K against popularity, personal frequency
  and random lists, with paired intervals.
- **Verdict rule:** supported if the model is more varied than popularity and beats both popularity
  and personal frequency on Recall@K (paired interval above 0); unsupported if personal frequency
  matches or beats it; inconclusive if the interval crosses 0.
- **You can say:** how much lists differ, and whether the model finds more of what customers buy
  next than a favorites list does.
- **You cannot say:** that variety is personalization. Random lists are as varied as possible and
  useless, and a favorites list is fully personal at no modeling cost.

## 3. Repeating favorites or finding new products?

"Why are we emailing people things they already buy? Is the model finding anything new?"

- **Establish:** the share of the list that is repeat (bought before the cutoff) versus new to the
  customer, whether each kind of slot turns into a purchase, and whether the model finds new
  purchases beyond what a rule finds. "New" means new to the customer, not new to the catalog.
- **Checks:** repeat and new slot shares; hit rate per slot type; Recall@K split by target type
  (repeat targets and new targets); each by history group.
- **Verdict rule:** report the repeat share as a description. "Finds useful new products":
  supported if the new-slot hit rate and new-target recall beat popularity and personal frequency
  with paired intervals above 0; unsupported if they do not; inconclusive if intervals cross 0.
- **You can say:** "Most of the list is buy-it-again; its few new suggestions sell at this rate;
  it finds this share of first-time purchases."
- **You cannot say:** that new-to-customer hits are serendipity the customer would not have found,
  or anything about cold-start items.
- **Research cross-check (optional):** the score decomposition in [methods.md](methods.md#score-decomposition-research)
  shows what puts a never-bought product in the list. It never decides the verdict.

## 4. What supports this product for this customer?

"Why is she getting this accessory? What is the model looking at?"

- **Establish:** which recorded facts relate to the product, kept apart from claims about what the
  model used; and whether the per-event scores point at the event that plausibly drives the
  recommendation or only at the most recent one.
- **Checks:** an evidence card with separate layers (recorded facts at the cutoff; model evidence:
  rank, score, per-event scores; revealed afterwards: later purchases). Reconcile the sampled
  subgraph's events with the source rows. Across sampled examples where a known trigger exists (a
  planted pattern, or a business rule such as "a starter product in the last 14 days"), how often
  the top-scored event is that trigger, against the newest-event rule and chance (1 over the events
  in context), with Wilson intervals and an exact McNemar test; repeat for examples where the
  trigger is not the newest event. Deletion check: remove events in score order, newest first and
  at random, rescore (needs approval), and compare how fast the product's score falls.
- **Verdict rule:** supported if the trigger rate beats chance and the newest-event rule
  (McNemar p < 0.05), including when the trigger is not the newest event, and score-order removal
  beats newest-first; unsupported if it does not beat the newest-event rule.
- **You can say:** what the customer did, and how often across similar examples the scores point
  at the trigger compared with taking the newest event.
- **You cannot say:** that a high per-event score means that event raised this product's score.
  There is one sampled subgraph per entity, so the same unsigned scores serve every product in its
  list; they cannot separate two products (that is Question 7). Scores are normalized within one
  example and do not compare across customers. Sampled examples are not the batch lists.

## 5. Does the list fit the shopping situation?

"She just bought an espresso machine. Are we suggesting the right accessories, or anything from the
kitchen aisle?"

- **Establish:** name the situation first (after a starter purchase; a replenishment cycle; a
  seasonal need). Then whether the list relates to it at the level the data supports (the matching
  collection, not just the category), and whether the model beats a rule built for it.
- **Checks:** for customers in the situation, label list slots by their relation to the trigger
  (same collection, same category other collection, other category) next to how often customers buy
  each class when shown. Build the situation rule from pre-cutoff co-occurrence (see
  [methods.md](methods.md#simple-rules)) and compare Recall@K with paired intervals, for the
  situation group and overall. If rescoring is approved, remove the trigger and compare the score
  change for same-collection and other-collection items.
- **Verdict rules:** the model against the situation rule, supported if the paired difference is
  above 0; and fit at the finer level, supported if both the slot share and the removal response
  favour the matching collection with intervals above 0.
- **You can say:** whether the model responds to the situation and at what level, and whether a
  simple rule does better for this group.
- **You cannot say:** that co-purchase means compatibility, or that a score response is an effect
  on sales. Timing checks (how overdue a repeat is) mean something only where the data has a cycle.

## 6. Where is the evidence strong or weak?

"For which customers can we trust these recommendations and these explanations?"

- **Establish:** per group, whether the model beats the best simple rule for that group, and which
  evidence (explanations, rescoring, outcomes only) exists for it.
- **Checks:** groups by history, fitted or excluded from fitting, and situation; per group the
  customer-cutoff count, Recall@K for the model and the group's best rule, the paired difference,
  and the findings of Questions 3 and 5 where the group is large enough. Summarize as a table a
  business owner can read: model ahead, tie, or rule ahead.
- **Verdict rule:** one verdict per group with the Question 2 rule against that group's best rule.
  "Trust the model over rules everywhere" is supported only if every group with 20 or more
  customers is model ahead.
- **You can say:** where the model is ahead, where a rule is, and where the data cannot tell.
- **You cannot say:** that a tie means equal performance (an interval crossing 0 is absence of
  evidence at this sample size), or that explanation evidence covers groups it was not sampled from.
  Picking the best rule per group on the same data slightly favours the rules: say so.

## 7. Why this product instead of another?

"Why is she shown this product and not the one just below it?"

Needs rescoring: ask first (see [methods.md](methods.md#rescoring-with-copies)). Research method.

- **Establish:** an answer specific to the pair, short, and checkable: remove the named events,
  rescore the same frozen model, and the rival ranks above the product.
- **Checks:** for a sample of customers, pair the #1 product with each of #2 to #5. Counterfactual
  removal (ACCENT): rank the customer's events by their exact single-removal reduction of the score
  gap, remove in that order until the pair swaps. Try every single event and every pair of events
  to get the true smallest set when it has one or two events. Compare with newest-first and random
  orders (several seeds). An order that never swaps the pair counts as one more than the events the
  model reads.
- **Verdict rule:** supported if, where a one- or two-event swapping set exists, ACCENT finds one of
  exactly that size in at least 90% of pairs, and its sets are smaller than newest-first's and
  random's (customer bootstrap interval of the mean paired difference below 0); unsupported if the
  second part fails; inconclusive otherwise. Report how often a short answer exists, outside the rule.
- **You can say:** "She is shown the camping product above the baking accessory because she bought
  it before: without that one purchase, the accessory would rank above it." Say it was checked by
  rescoring.
- **You cannot say:** that this is the only reason (other sets may swap the pair), that it is why
  the customer buys, or that a short answer always exists. Where none does, the model's preference
  is spread over many events: say that.

## 8. Did the model learn the expected pattern?

"We expected 'starter, then a matching accessory'. Did the model pick that up, or does it just
score well?"

Needs rescoring for lines A, B and D (ask first) and embeddings for line C. Research methods for B
and C. Accuracy cannot answer this: two models with the same test metric can differ completely.

- **Establish:** whether the pattern is in the model, in how it behaves and in what it stores, at
  the level it is expected (the collection, not just the category). On real data with no planted
  pattern, use one the data shows (for example "customers keep buying in the category of their
  latest purchase") and say that is what was checked.
- **Lines of evidence, each with its own baseline:**
  - **A. Behavior:** remove the trigger event and check that the matching items' scores fall,
    against removing a similar-age event (exact McNemar on the paired outcomes).
  - **B. Influence:** is the trigger ACCENT's most influential event for the matching item, against
    the newest event?
  - **C. Representation:** in the score decomposition, is there a feature that tracks the trigger
    (correlation at least 0.3), puts its item weight on the matching items, and tracks the trigger
    better than a long-run preference does?
  - **D. Specificity:** does removing the trigger lower same-collection items more than
    same-category items of other collections (interval below 0)?
- **Verdict rule:** supported (learned as expected) if A to D all hold; partly (responds to the
  trigger, not as expected, or not fully measured) if A holds and another line fails or cannot be
  measured; unsupported if A fails. Test metrics are shown but are not part of the rule.
- **You can say:** "The model reacts to a starter purchase, but at the category level: it treats
  the category's accessories alike." And: "Accuracy alone does not tell you whether a model learned
  a pattern."
- **You cannot say:** the pattern was learned, without the qualification; or that a retrain will
  keep it. Rerun these lines after every retrain before reusing the answer.
