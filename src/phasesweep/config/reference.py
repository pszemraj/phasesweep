"""Query the packaged config_reference.yaml (help, typo suggestions, error hints) without importing tracker SDKs."""

from __future__ import annotations

import difflib
import functools
import importlib.resources
import json
import re
import textwrap
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from typing import Literal

from phasesweep._metadata import __version__

_SECTION = re.compile(r"# -{10} (.+?) -{10}")
_ENTRY = re.compile(r"( *)(- )?([\w.-]+): (.+)")
_BLOCK = re.compile(r"([A-Z][A-Za-z0-9]*):")
_MERGE = re.compile(r"( *)<<: (\S+)")
_TYPE_PART = re.compile(r"(.+?)(?: = .*| \(required\))")
_VARIANT_SIGNATURE = re.compile(r'"([^"\n]+)" \(required\)')
_BRACKETS = re.compile(r"\[[^\]]*\]")
_TAG = re.compile(r"\[type=[^\]]*\]")
_TAG_NAME = re.compile(r"\[type=([^\]]*)\]")
_MAP_KEY = "<key>"
_DOC_ROOT = re.compile(r"(?:\.\./)+(?=docs/)")


@dataclass(frozen=True)
class ReferenceEntry:
    """One documented config key.

    :param str path: Documented path, with ``[]`` after list keys, ``[type=...]`` after a discriminated key whose variant it belongs to, and ``<key>`` for user-chosen map keys.
    :param str signature: The ``type = default`` or ``type (required)`` text after the key.
    :param tuple[str, ...] comments: The comment lines above the entry, without ``#``.
    :param str section: Title of the reference section the entry sits in; an entry expanded from a shared block takes the section of the key that uses the block.
    :param tuple[str, ...] blocks: Shared blocks the entry was expanded from, outermost first; empty for a key written out at its own path.
    """

    path: str
    signature: str
    comments: tuple[str, ...]
    section: str
    blocks: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReferenceRules:
    """Comment lines that govern a group of entries rather than one key.

    :param Literal["section", "block"] kind: ``section`` for the rule block at the head of a reference section, ``block`` for the opening comment of a shared block.
    :param str name: Section title or shared-block name.
    :param tuple[str, ...] lines: The comment lines, without ``#``.
    """

    kind: Literal["section", "block"]
    name: str
    lines: tuple[str, ...]

    @property
    def title(self) -> str:
        """Name the group as ``explain`` heads it.

        :return str: ``Section <title>`` or ``Shared block <name>``.
        """
        return f"Section {self.name}" if self.kind == "section" else f"Shared block {self.name}"


@dataclass(frozen=True)
class _Block:
    """One shared block definition, before expansion.

    :param tuple[str, ...] opening: Comment lines directly above the block name, without ``#``.
    :param tuple[str, ...] body: The block's lines, dedented so its fields start at column 0.
    """

    opening: tuple[str, ...]
    body: tuple[str, ...]


@dataclass(frozen=True)
class Reference:
    """A parsed reference: expanded entries plus the rule lines that govern them.

    :param tuple[ReferenceEntry, ...] entries: One entry per documented key and variant.
    :param dict[str, tuple[str, ...]] section_rules: Rule lines at the head of each section.
    :param dict[str, tuple[str, ...]] block_rules: Opening comment of each shared block.
    :param tuple[str, ...] notes: General notes from the reference header.
    """

    entries: tuple[ReferenceEntry, ...]
    section_rules: dict[str, tuple[str, ...]]
    block_rules: dict[str, tuple[str, ...]]
    notes: tuple[str, ...]

    def rules_for(self, entries: Iterable[ReferenceEntry]) -> tuple[ReferenceRules, ...]:
        """Collect the section rules and shared-block descriptions that govern some entries.

        :param Iterable[ReferenceEntry] entries: Entries of this reference, in output order.
        :return tuple[ReferenceRules, ...]: Each group with lines once, in order of first use: an entry's section first, then its shared blocks from the outermost.
        """
        groups: dict[tuple[str, str], ReferenceRules] = {}
        for entry in entries:
            section = ReferenceRules(
                "section", entry.section, self.section_rules.get(entry.section, ())
            )
            for group in (
                section,
                *(
                    ReferenceRules("block", name, self.block_rules.get(name, ()))
                    for name in entry.blocks
                ),
            ):
                if group.lines:
                    groups.setdefault((group.kind, group.name), group)
        return tuple(groups.values())


def plain_path(path: str) -> str:
    """Normalize a key as a user types it to the dotted form lookups compare (``phases[].sampler`` and ``phases.0.sampler`` become ``phases.sampler``).

    :param str path: A documented path or a user-typed key.
    :return str: Dotted path without list markers, variant tags or indexes.
    """
    stripped = _BRACKETS.sub("", path.strip())
    return ".".join(part for part in stripped.split(".") if part and not part.isdigit())


def _segments(path: str) -> tuple[str, ...]:
    """Split a key into its plain segments.

    :param str path: A documented path or a user-typed key.
    :return tuple[str, ...]: The segments of :func:`plain_path`.
    """
    plain = plain_path(path)
    return tuple(plain.split(".")) if plain else ()


def _split_blocks(lines: list[str]) -> tuple[list[str], dict[str, _Block]]:
    """Take the shared-block definitions (a column-0 ``Name:`` line, its comment lines above and indented body below) out of the reference lines.

    :param list[str] lines: Reference lines.
    :raises ValueError: If a block name repeats or a block has no fields.
    :return tuple[list[str], dict[str, _Block]]: The remaining lines, and each block by name.
    """
    rest: list[str] = []
    blocks: dict[str, _Block] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        head = _BLOCK.fullmatch(line)
        if head is None:
            rest.append(line)
            index += 1
            continue
        name = head[1]
        if name in blocks:
            raise ValueError(f"Duplicate shared block: {name}")
        opening: list[str] = []
        while rest and rest[-1].startswith("#") and _SECTION.fullmatch(rest[-1]) is None:
            opening.insert(0, rest.pop().removeprefix("#").strip())
        index += 1
        body: list[str] = []
        while index < len(lines) and (not lines[index].strip() or lines[index].startswith(" ")):
            body.append(lines[index])
            index += 1
        while body and not body[-1].strip():
            rest.append(body.pop())
        if not body:
            raise ValueError(f"Shared block {name} has no fields")
        blocks[name] = _Block(tuple(opening), tuple(textwrap.dedent("\n".join(body)).splitlines()))
    return rest, blocks


def _used_blocks(signature: str, blocks: dict[str, _Block]) -> list[str]:
    """Find the shared blocks used as the entry's type alternatives.

    :param str signature: Signature text after the key.
    :param dict[str, _Block] blocks: Shared blocks by name.
    :return list[str]: Block names in signature order.
    """
    head = _TYPE_PART.fullmatch(signature)
    return [
        name
        for part in (head[1] if head else signature).split(" | ")
        if (name := part.strip()) in blocks
    ]


def _expand(
    lines: Sequence[str],
    blocks: dict[str, _Block],
    chain: tuple[str, ...],
) -> list[tuple[str, tuple[str, ...]]]:
    """Inline shared blocks at their use sites: a key naming blocks gets their fields as children, a ``<<: Name`` line becomes them at its own indent.

    :param Sequence[str] lines: Reference lines without block definitions.
    :param dict[str, _Block] blocks: Shared blocks by name.
    :param tuple[str, ...] chain: Blocks being expanded around these lines, outermost first.
    :raises ValueError: A block is unknown or recursively includes itself.
    :return list[tuple[str, tuple[str, ...]]]: Each expanded line with the blocks it came from.
    """
    out: list[tuple[str, tuple[str, ...]]] = []
    for line in lines:
        merge = _MERGE.fullmatch(line)
        match = _ENTRY.fullmatch(line)
        if merge is not None:
            names = [merge[2]]
            depth = len(merge[1])
        elif match is not None and (names := _used_blocks(match[4], blocks)):
            out.append((line, chain))
            depth = len(match[1]) + (4 if match[2] else 2)
        else:
            out.append((line, chain))
            continue
        for name in names:
            if name not in blocks:
                raise ValueError(f"Unknown shared block: {name}")
            if name in chain:
                raise ValueError(f"Shared block {name} includes itself")
            body = [" " * depth + text if text else "" for text in blocks[name].body]
            out.extend(_expand(body, blocks, (*chain, name)))
    return out


def _parse(text: str) -> Reference:
    """Parse entries, their governing rules, and the reference header's general notes.

    :param str text: Contents of ``config_reference.yaml``.
    :raises ValueError: A line or block cannot be parsed, or a documented path repeats.
    :return Reference: Entries in file order, with each block's fields at its use sites.
    """
    rest, blocks = _split_blocks(text.splitlines())
    entries: list[ReferenceEntry] = []
    section_rules: dict[str, tuple[str, ...]] = {}
    seen: set[str] = set()
    stack: list[tuple[int, str]] = []
    comments: list[str] = []
    section = ""
    keyed = False
    header: list[tuple[str, ...]] = []
    for line, chain in _expand(rest, blocks, ()):
        stripped = line.lstrip()
        if not stripped:
            if comments and not keyed:
                if section:
                    section_rules[section] = (*section_rules.get(section, ()), *comments)
                else:
                    header.append(tuple(comments))
            comments.clear()
            continue
        if stripped.startswith("#"):
            title = _SECTION.fullmatch(stripped)
            if title is not None:
                if not section and not keyed and comments:
                    header.append(tuple(comments))
                section = title[1]
                keyed = False
                comments.clear()
            else:
                comments.append(stripped.removeprefix("#").strip())
            continue
        match = _ENTRY.fullmatch(line)
        if match is None:
            raise ValueError(f"Unrecognized reference entry: {line}")
        indent = len(match[1]) + (2 if match[2] else 0)
        key, signature = match[3], match[4]
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if stack and stack[-1][1] == "search_space":
            key = _MAP_KEY
        tag = _VARIANT_SIGNATURE.fullmatch(signature) if key == "type" else None
        if tag is not None:
            parent_indent, parent = stack[-1]
            stack[-1] = (parent_indent, parent.split("[type=", 1)[0] + f"[type={tag[1]}]")
        path = ".".join([*(part for _, part in stack), key])
        if path in seen:
            raise ValueError(f"Duplicate documented path: {path}")
        seen.add(path)
        entries.append(ReferenceEntry(path, signature, tuple(comments), section, chain))
        stack.append((indent, key + ("[]" if signature.startswith("list[") else "")))
        comments.clear()
        keyed = True
    return Reference(
        tuple(entries),
        section_rules,
        {name: block.opening for name, block in blocks.items()},
        header[1] if len(header) >= 2 else (),
    )


def reference_notes() -> tuple[str, ...]:
    """Return the general notes from the packaged reference header.

    :return tuple[str, ...]: The notes in file order, without comment markers.
    """
    return packaged_reference().notes


def _editable_install() -> bool:
    """Return whether installed metadata identifies an editable checkout.

    :return bool: Whether the package was installed from an editable directory.
    """
    try:
        direct_url = distribution("phasesweep").read_text("direct_url.json")
    except PackageNotFoundError:
        return False
    if direct_url is None:
        return False
    metadata = json.loads(direct_url)
    if not isinstance(metadata, dict):
        return False
    directory = metadata.get("dir_info")
    return isinstance(directory, dict) and directory.get("editable") is True


def pin_documentation_links(text: str) -> str:
    """Resolve checkout-relative guide links for use outside the repository.

    :param str text: Packaged text containing relative paths to the guides.
    :return str: Text with release-tag URLs, or main when no published revision is known.
    """
    released = re.fullmatch(r"\d+\.\d+\.\d+", __version__) is not None
    ref = f"v{__version__}" if released and not _editable_install() else "main"
    return _DOC_ROOT.sub(
        f"https://github.com/pszemraj/phasesweep/blob/{ref}/",
        text,
    )


def _reference_text() -> str:
    """Read the packaged reference with documentation links pinned for this installation.

    :return str: Contents of ``phasesweep/config_reference.yaml``.
    """
    resource = importlib.resources.files("phasesweep").joinpath("config_reference.yaml")
    return pin_documentation_links(resource.read_text(encoding="utf-8"))


@functools.cache
def packaged_reference() -> Reference:
    """Parse the packaged reference once.

    :raises ValueError: The packaged reference does not parse.
    :return Reference: The packaged reference with its shared blocks expanded.
    """
    return _parse(_reference_text())


def top_level_entries() -> tuple[ReferenceEntry, ...]:
    """Return the entries of the top-level config keys, in file order.

    :return tuple[ReferenceEntry, ...]: One entry per key of the experiment mapping.
    """
    return tuple(entry for entry in packaged_reference().entries if "." not in entry.path)


def first_sentence(entry: ReferenceEntry, limit: int | None) -> str:
    """Return the first sentence of an entry's description, shortened to fit a listing.

    :param ReferenceEntry entry: A documented key.
    :param int | None limit: Longest result in characters; a longer sentence is cut at a word boundary and ends in ``...``. None keeps the whole sentence.
    :return str: The first sentence, or an empty string when the entry has no comments.
    """
    if not entry.comments:
        return ""
    head = re.match(r"(.+?[.!?])(?:\s|$)", entry.comments[0])
    sentence = head[1] if head else entry.comments[0]
    if limit is None or len(sentence) <= limit:
        return sentence
    return sentence[: limit - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."


@functools.cache
def _display_by_segments() -> dict[tuple[str, ...], str]:
    """Map each documented plain path to the display path of its first entry.

    :return dict[tuple[str, ...], str]: Display path keyed by plain segments.
    """
    display: dict[tuple[str, ...], str] = {}
    for entry in packaged_reference().entries:
        display.setdefault(_segments(entry.path), _TAG.sub("", entry.path))
    return display


@functools.cache
def _variant_tags() -> dict[tuple[str, ...], frozenset[str]]:
    """Collect the discriminator values the reference documents below each key.

    :return dict[tuple[str, ...], frozenset[str]]: Tag names such as ``json_envelope`` or ``sha256``, keyed by the plain segments of the key they select a variant of.
    """
    tags: dict[tuple[str, ...], set[str]] = {}
    for entry in packaged_reference().entries:
        for marker in _TAG_NAME.finditer(entry.path):
            owner = _segments(entry.path[: marker.start()])
            tags.setdefault(owner, set()).add(marker[1])
    return {owner: frozenset(names) for owner, names in tags.items()}


def _matches(entry_segments: tuple[str, ...], query: tuple[str, ...]) -> bool:
    """Tell whether a query is a segment prefix of an entry, with ``<key>`` as a wildcard.

    :param tuple[str, ...] entry_segments: Plain segments of a documented path.
    :param tuple[str, ...] query: Plain segments the user asked about.
    :return bool: True when the entry is the queried key or sits below it.
    """
    if len(entry_segments) < len(query):
        return False
    pairs = zip(entry_segments, query, strict=False)
    return all(part in (wanted, _MAP_KEY) for part, wanted in pairs)


def lookup(key: str) -> tuple[ReferenceEntry, ...]:
    """Return the entries for a key and everything below it: one per ``[type=...]`` variant sharing it, a ``<key>`` segment matching a dotted trainer key, an empty key matching all.

    :param str key: A key as the reference or a user spells it.
    :return tuple[ReferenceEntry, ...]: Matching entries in file order, empty when none match.
    """
    query = _segments(key)
    entries = packaged_reference().entries
    paths = [_segments(entry.path) for entry in entries]
    owners = {path[: path.index(_MAP_KEY)] for path in paths if _MAP_KEY in path}
    for owner in owners:
        if query[: len(owner)] != owner or len(query) <= len(owner):
            continue
        suffixes = [path[len(owner) + 1 :] for path in paths if path[: len(owner)] == owner]
        end = next(
            (
                index
                for index in range(len(owner) + 1, len(query))
                if any(suffix and _matches(suffix, query[index:]) for suffix in suffixes)
            ),
            len(query),
        )
        query = (*owner, _MAP_KEY, *query[end:])
        break
    return tuple(entry for entry, path in zip(entries, paths, strict=True) if _matches(path, query))


def closest(key: str) -> tuple[str, ...]:
    """Suggest up to three documented keys, trying suffixes and misplaced top-level keys or headings before misspellings.

    :param str key: The unmatched key as the user typed it.
    :return tuple[str, ...]: Distinct documented keys without variant tags, best first.
    """
    limit = 3
    query = _segments(key)
    if not query:
        return ()
    by_segments = _display_by_segments()
    ranked = [
        segments
        for segments in by_segments
        if len(segments) >= len(query) and segments[-len(query) :] == query
    ]
    if not ranked:
        # A shared prefix can crowd out the intended key, e.g. phases[].observations
        # looks closer to unrelated phase controls than to the index's Observations section.
        for entry in top_level_entries():
            if query[-1].casefold() in (entry.path, entry.section.casefold()):
                ranked.append(_segments(entry.path))
                break
        joined = {".".join(segments): segments for segments in by_segments}
        ranked.extend(
            joined[name]
            for name in difflib.get_close_matches(
                ".".join(query), list(joined), n=limit, cutoff=0.6
            )
        )
        leaves: dict[str, list[tuple[str, ...]]] = {}
        for segments in by_segments:
            leaves.setdefault(segments[-1], []).append(segments)
        for leaf in difflib.get_close_matches(query[-1], list(leaves), n=limit, cutoff=0.75):
            ranked.extend(leaves[leaf])
    suggestions: list[str] = []
    for segments in ranked:
        if (display := by_segments[segments]) not in suggestions:
            suggestions.append(display)
    return tuple(suggestions[:limit])


def closest_for_unknown(loc: Sequence[int | str]) -> str | None:
    """Name the documented key an unknown config key most likely meant: the same name at another level, or a near spelling.

    A suggestion that only shares the unknown key's parent says nothing about the key itself, so
    the suggested key's own name has to resemble it. A field of another variant cannot suggest
    itself when the variant tag is dropped.

    :param Sequence[int | str] loc: Pydantic ``loc`` of an unknown-key error.
    :return str | None: One documented key as a user types it, or None when none ends in a similar name.
    """
    if not loc:
        return None
    name = str(loc[-1])
    for key in closest(".".join(str(part) for part in loc)):
        if difflib.get_close_matches(name, [_segments(key)[-1]], n=1, cutoff=0.75):
            return None if key == loc_to_path(loc) else key
    return None


def _with_variant_heads(entries: tuple[ReferenceEntry, ...]) -> tuple[ReferenceEntry, ...]:
    """Put each variant's ``type`` entry above the first of its fields that ``entries`` holds without it.

    A variant's opening comment, which describes it and states what it requires, sits on its ``type`` entry.

    :param tuple[ReferenceEntry, ...] entries: Matching entries in file order.
    :return tuple[ReferenceEntry, ...]: The entries, each variant's ``type`` entry once, in file order.
    """
    by_path = {entry.path: entry for entry in packaged_reference().entries}
    shown = {entry.path for entry in entries}
    out: list[ReferenceEntry] = []
    for entry in entries:
        for marker in _TAG.finditer(entry.path):
            head = by_path.get(f"{entry.path[: marker.end()]}.type")
            if head is not None and head.path not in shown:
                out.append(head)
                shown.add(head.path)
        out.append(entry)
    return tuple(out)


def lookup_or_suggest(key: str) -> tuple[tuple[ReferenceEntry, ...], tuple[str, ...]]:
    """Find entries for a supplied key, with each matched variant's ``type`` entry, suggesting alternatives only on a miss.

    :param str key: User-typed key; an empty normalized path matches nothing.
    :return tuple[tuple[ReferenceEntry, ...], tuple[str, ...]]: Entries and suggestions.
    """
    entries = _with_variant_heads(lookup(key)) if plain_path(key) else ()
    return entries, () if entries else closest(key)


def loc_to_path(loc: Sequence[int | str]) -> str | None:
    """Map a validation error location to the deepest documented key it points into, dropping list indexes and tags and stopping at the first undocumented segment.

    :param Sequence[int | str] loc: Pydantic ``loc`` of one validation error.
    :return str | None: The documented key as a user types it, or None when no prefix is documented.
    """
    by_segments = _display_by_segments()
    tags = _variant_tags()
    prefix: tuple[str, ...] = ()
    tagged_at: tuple[str, ...] | None = None
    for part in loc:
        if isinstance(part, int):
            continue
        if prefix != tagged_at and part in tags.get(prefix, ()):
            tagged_at = prefix
            continue
        if (candidate := (*prefix, part)) in by_segments or (
            candidate := (*prefix, _MAP_KEY)
        ) in by_segments:
            prefix = candidate
        else:
            break
    return by_segments.get(prefix)
