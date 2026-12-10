# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from typing import Iterator

from huggingface_hub.errors import (
    BucketNotFoundError,
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from kumo_core.sources.errors import (
    PermanentSourceError,
    ReconnectRequiredError,
    SourceAccessDeniedError,
    SourceNotFoundError,
    TransientSourceError,
)


@contextmanager
def translated(name: str) -> Iterator[None]:
    try:
        yield
    except GatedRepoError as error:
        raise SourceAccessDeniedError(
            f'{name} is gated: accept its access conditions on the Hub and '
            f'read with a token of an account that did.', table=name) from error
    except (RepositoryNotFoundError, BucketNotFoundError) as error:
        raise SourceNotFoundError(
            f'{name} does not exist, or is private and needs a token that '
            f'can read it.', table=name) from error
    except RevisionNotFoundError as error:
        raise SourceNotFoundError(
            f'{name} names a revision that does not exist.',
            table=name) from error
    except (EntryNotFoundError, FileNotFoundError) as error:
        raise SourceNotFoundError(f'{name} does not exist.',
                                  table=name) from error
    except HfHubHTTPError as error:
        status = error.response.status_code
        if status == 401:
            raise ReconnectRequiredError(
                f'The Hub rejected the token reading {name}: {error}',
                table=name) from error
        if status == 403:
            raise SourceAccessDeniedError(
                f'The token cannot read {name}: {error}', table=name) from error
        if status == 429 or status >= 500:
            raise TransientSourceError(
                f'Reading {name} failed and may succeed on a retry: {error}',
                table=name) from error
        raise PermanentSourceError(f'Reading {name} failed: {error}',
                                   table=name) from error
