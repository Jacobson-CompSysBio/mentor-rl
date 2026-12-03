"""Seeded natural-language wording for S2 v4 reasoning.

S2 v3 rendered every reasoning branch as one fixed sentence, so all 512
training rows of a type read the same way (19 of the 22 zero-call reject types
had a single sentence each). v4 keeps what each sentence says fixed by the
row's facts and varies only how it is said:

* Each sentence slot has several reviewed phrasings, written as plain English
  (no JSON or bracketed lists).
* A row's choice for a slot is a pure function of a seed string and the slot
  name, so rebuilding a corpus reproduces it byte for byte, and two slots in
  the same row are chosen independently.
* The facts in a phrasing come only from the values passed in, so a choice can
  change the wording but never the content.
"""
import hashlib
import re


def choose(seed, slot, options):
    """One of options, picked by the seed and slot name alone."""
    if not options:
        raise ValueError(f'no phrasings for slot {slot}')
    digest = hashlib.sha256(f'{seed}\x1f{slot}'.encode()).digest()
    return options[int.from_bytes(digest[:8], 'big') % len(options)]


def fill(seed, slot, options, **values):
    """A chosen phrasing with its values filled in, for use inside a sentence."""
    return choose(seed, slot, options).format(**values)


def say(seed, slot, options, **values):
    """A chosen phrasing as a sentence. A phrasing that opens with a value (a gene
    or layer ID) keeps it exactly; only a leading English word is capitalized."""
    template = choose(seed, slot, options)
    text = template.format(**values)
    return text if template.startswith('{') else text[0].upper() + text[1:]


def listed(values):
    """Values as an English list in their given order: A, B and C."""
    values = [str(v) for v in values]
    if not values:
        raise ValueError('an English list needs at least one value')
    if len(values) == 1:
        return values[0]
    return ', '.join(values[:-1]) + ' and ' + values[-1]


# Identifiers and numbers vary from row to row; masking them leaves the sentence
# template, which is what the diversity count compares.
_MASKS = (
    (re.compile(r'\bev_[0-9A-Za-z_]+'), '<evidence>'),
    (re.compile(r'\bENSG\d+'), '<gene>'),
    (re.compile(r'\b[A-Za-z][\w.+-]*:[\w.+:-]+'), '<layer>'),
    (re.compile(r'\b\d+(\.\d+)?\b'), '<n>'),
)


def masked(text):
    """Text with evidence IDs, gene IDs, layer IDs and numbers replaced by placeholders."""
    for pattern, placeholder in _MASKS:
        text = pattern.sub(placeholder, text)
    return text
