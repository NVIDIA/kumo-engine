# kumo-hf

Hugging Face Hub source and sink plugins for `kumo-engine`'s `HFConnector`.
Locations use the Hub's own `hf://` grammar: `hf://datasets/org/name[@revision][/path]`,
`hf://[models/]org/name[@revision][/path]` and `hf://buckets/namespace/name[/path]`.

A repository read resolves its revision (default `main`) to a commit once and reads every
file at that commit; the commit is the table's data version. Buckets have no revisions: a
bucket read is stamped with its files' content hashes and downloads them by those hashes.
Whole files download through `huggingface_hub`, using Xet where the Hub stores the file
there; core handles layout, CSV/Parquet conversion and local output.

Buckets are written as object storage. A repository artifact is staged locally and lands
as one commit on the revision's branch; overwriting a directory deletes the old one in that
commit. Repositories are never created.

From the repository root, run the public tests without network access:

```bash
python3 scripts/test_public.py --group hf
```
