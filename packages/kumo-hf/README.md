# kumo-hf

Hugging Face Hub plugins for `kumo-engine`'s `HFConnector` (`pip install 'kumo-engine[hf]'`),
addressed as `hf://datasets/org/name[@revision][/path]`, `hf://[models/]org/name[@revision][/path]`
and `hf://buckets/namespace/name[/path]`.

A repository read resolves its revision to one commit and reads every file there. Its data
version hashes the files' content ids, so commits that don't touch a table keep its version.
A bucket read is stamped with its files' content hashes and downloads them by those hashes.

Buckets are written as object storage. A repository artifact lands as one commit; overwriting
a directory deletes the old one in that commit. Repositories are never created.

Run the tests with `python -m pytest` in this directory.
