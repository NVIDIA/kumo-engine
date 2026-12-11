# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from typing import Iterator

from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from kumo_core.sources.errors import (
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
            f'use a token of an account that did.', table=name) from error
    except RepositoryNotFoundError as error:
        raise SourceNotFoundError(
            f'{name} does not exist, or is private and needs a token that '
            f'can read it.', table=name) from error
    except RevisionNotFoundError as error:
        raise SourceNotFoundError(
            f'{name} names a revision that does not exist.',
            table=name) from error
    except HfHubHTTPError as error:
        status = error.response.status_code
        if status == 429 or status >= 500:
            raise TransientSourceError(
                f'The Hub refused {name} for now; retry.',
                table=name) from error
        raise


@contextmanager
def writing(name: str) -> Iterator[None]:
    try:
        yield
    except HfHubHTTPError as error:
        status = error.response.status_code
        if status == 403:
            raise PermissionError(
                f'The token cannot write {name}; it needs write access.'
            ) from None
        if status == 412:
            raise TransientSourceError(
                f'{name} moved since it was checked; retry the write.',
                table=name) from None
        raise
