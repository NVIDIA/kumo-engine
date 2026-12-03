# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the objective comparison from the demo's loader batches."""

from xml.etree.ElementTree import Element, SubElement, tostring

import torch
from IPython.display import SVG, display


WIDTH = 980
BACKGROUND = "#f7fafc"
INK = "#172a3a"
MUTED = "#4a6072"
BLUE = "#dfedf8"
GREEN = "#e4f2e9"
LAVENDER = "#ece8fa"
ROSE = "#fbe3e9"
BORDER = "#c6d5e0"


def _figure(height):
    figure = Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(WIDTH),
            "height": str(height),
            "viewBox": f"0 0 {WIDTH} {height}",
            "font-family": "DejaVu Sans, sans-serif",
            "role": "img",
        },
    )
    _box(figure, 0, 0, WIDTH, height, fill=BACKGROUND, radius=0)
    return figure


def _text(figure, x, y, value, *, size=11, color=INK, weight="normal", align="start"):
    SubElement(
        figure,
        "text",
        {
            "x": str(x),
            "y": str(int(figure.attrib["height"]) - y),
            "font-size": f"{size * 100 / 72:.2f}",
            "font-weight": weight,
            "fill": color,
            "text-anchor": align,
            "dominant-baseline": "central",
        },
    ).text = str(value)


def _box(figure, x, y, width, height, *, fill="white", edge="none", radius=6):
    SubElement(
        figure,
        "rect",
        {
            "x": str(x),
            "y": str(int(figure.attrib["height"]) - y - height),
            "width": str(width),
            "height": str(height),
            "rx": str(radius),
            "fill": fill,
            "stroke": edge,
            "stroke-width": "1.4",
        },
    )


def _display(figure, alt):
    description = Element("desc")
    description.text = alt
    figure.insert(0, description)
    figure.set("aria-label", alt)
    display(SVG(data=tostring(figure, encoding="unicode")))


def _event_rows(history):
    sequence = history["sequence"]
    return [indices[valid].tolist() for indices, valid in zip(
        sequence["event_indices"], sequence["valid"], strict=True,
    )]


def _original_values(batch):
    target = batch.targets["masked"]
    return torch.where(target["valid"], target["values"], batch.inputs["history"]["value_ids"])


def _ids(values):
    return "[" + ", ".join(str(value) for value in values) + "]"


def show_objectives(*, masked_task, masked, causal_task, causal, numeric_batch, customer_id):
    """Compare the two objectives across a boundary between consecutive purchases."""
    row = masked.metadata["entity_ids"].tolist().index(customer_id)
    assert masked.metadata["sample_ids"] == causal.metadata["sample_ids"]
    assert torch.equal(masked.inputs["profile"]["value_ids"], causal.inputs["profile"]["value_ids"])
    history = masked.inputs["history"]
    event_rows = _event_rows(history)[row]
    if len(event_rows) < 2:
        raise ValueError("The comparison needs at least two purchases for the selected customer.")
    masked_target = masked.targets["masked"]
    first_masked = next(
        i for i, event in enumerate(event_rows) if masked_target["valid"][event].any()
    )
    first_event = min(first_masked, len(event_rows) - 2)
    shown_events = event_rows[first_event:first_event + 2]
    originals = _original_values(masked)[event_rows].tolist()
    original = originals[first_event]
    mask_id = masked_task.spaces["retail"].special(role="mask")
    grouped = []
    for event in shown_events:
        masked_ids = history["value_ids"][event].tolist()
        masked_values = ["[MASK]" if value == mask_id else value for value in masked_ids]
        recovery = [int(value) if is_valid else "—" for value, is_valid in zip(
            masked_target["values"][event], masked_target["valid"][event], strict=True,
        )]
        grouped.append((masked_values, recovery))

    numeric_row = numeric_batch.metadata["entity_ids"].tolist().index(customer_id)
    assert masked.metadata["as_of_time"][row] == numeric_batch.metadata["as_of_time"][numeric_row]
    price_block = numeric_batch.inputs["history"]["price"]
    newest_prices = price_block["values"][numeric_row][price_block["valid"][numeric_row]]
    price = newest_prices[-len(event_rows):][first_event].item()
    history_output = masked_task.output(name="history")
    assert history_output.field(name="price").encode(value=price) == original[1]
    labels = {}
    for field in ("article", "channel"):
        binding = history_output.field(name=field)
        for value, _ in binding.encoder.entries:
            labels[binding.encode(value=value)] = f"{field.title()} {value}"

    eot = causal_task.spaces["retail"].special(role="separator")
    stream = [token for values in originals for token in (*values, eot)]
    next_target = causal.targets["next_token"]
    valid = next_target["valid"][row]
    flat_input = causal.inputs["history"]["value_ids"][row][valid].tolist()
    flat_target = next_target["values"][row][valid].tolist()
    assert flat_input == stream[:-1] and flat_target == stream[1:]
    event_width = len(original) + 1
    start = first_event * event_width
    # End the input excerpt after the second purchase's last field.
    excerpt = slice(start, start + 2 * event_width - 1)
    causal_rows = [
        ["[EOT]" if value == eot else value for value in ids[excerpt]]
        for ids in (flat_input, flat_target)
    ]

    figure = _figure(326)
    _text(
        figure, 20, 303, f"Customer {customer_id} · two purchases, two objectives",
        size=15, weight="bold",
    )
    _box(figure, 20, 255, 940, 29, fill="white", edge=BORDER)
    purchase_names = [f"Purchase {first_event + i + 1}" for i in range(2)]
    _text(figure, 34, 269, purchase_names[0], size=10.5, weight="bold")
    for x, text in zip((180, 445, 758), (
        f"{labels[original[0]]} → ID {original[0]}",
        f"Price {price:.5f} → bucket ID {original[1]}",
        f"{labels[original[2]]} → ID {original[2]}",
    ), strict=True):
        _text(figure, x, 269, text, size=10.5)

    colors = (BLUE, GREEN)
    for x, title, caption in (
        (20, "Grouped + masked", "Separate field rows for each purchase."),
        (505, "Flat + next token", "One token stream across both purchases."),
    ):
        _box(figure, x, 41, 455, 204, fill="white", edge=BORDER)
        _text(figure, x+14, 222, title, size=13, weight="bold")
        _text(figure, x+14, 201, caption, size=10, color=MUTED)

    for purchase, (name, (inputs, targets)) in enumerate(zip(purchase_names, grouped, strict=True)):
        y = 178 - 73 * purchase
        _text(figure, 34, y, name, size=10, weight="bold")
        for offset, label, values in ((26, "Input", inputs), (51, "Target", targets)):
            _text(figure, 34, y-offset, label, size=10)
            for position, value in enumerate(values):
                left = 99 + 88 * position
                color = ROSE if value == "[MASK]" else colors[purchase]
                _box(figure, left, y-offset-10, 76, 20, fill=color)
                _text(figure, left+38, y-offset, value, size=10.5, align="middle")

    token_left, token_step, token_width = 579, 52, 46
    for purchase, name in enumerate(purchase_names):
        first_column = purchase * event_width
        last_column = min(first_column + event_width - 1, len(causal_rows[0]) - 1)
        center = token_left + (first_column + last_column) * token_step / 2 + token_width / 2
        _text(figure, center, 178, name, size=10, weight="bold", align="middle")
    for shift, y, label, values in (
        (0, 150, "Input", causal_rows[0]),
        (1, 119, "Target", causal_rows[1]),
    ):
        _text(figure, 519, y, label, size=10, weight="bold")
        for position, value in enumerate(values):
            left = token_left + position * token_step
            fill = LAVENDER if value == "[EOT]" else colors[(position + shift) // event_width]
            edge = INK if position == event_width - 1 else "none"
            _box(figure, left, y-11, token_width, 22, fill=fill, edge=edge)
            _text(figure, left+token_width/2, y, value, size=10.5, align="middle")

    next_purchase = causal_rows[1][event_width-1]
    _text(figure, 519, 82, f"At [EOT], the next target is {next_purchase}.", size=10, color=MUTED)
    _text(
        figure, 519, 59, f"{next_purchase} is also the first input of {purchase_names[1].lower()}.",
        size=10, color=MUTED,
    )

    _text(
        figure, 20, 16,
        "Both have a separate profile from older purchases. A dash marks an ignored target.",
        size=10, color=MUTED,
    )
    _display(figure, (
        f"Customer {customer_id} has two grouped purchase rows. "
        f"{purchase_names[0]} has input {_ids(grouped[0][0])} and target {_ids(grouped[0][1])}. "
        f"{purchase_names[1]} has input {_ids(grouped[1][0])} and target {_ids(grouped[1][1])}. "
        f"The flat input {_ids(causal_rows[0])} predicts {_ids(causal_rows[1])}. "
        f"After the first end-of-transaction marker, {next_purchase} starts the next purchase."
    ))
