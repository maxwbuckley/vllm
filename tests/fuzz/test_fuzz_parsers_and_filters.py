# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Property-based fuzz tests for CPU-runnable vLLM parsers and build filters.

Runs on standard CPU CI runners without GPU or compiled C++ extensions.
Use `HYPOTHESIS_PROFILE=deep` for longer fuzz runs.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_parser_engine_modules():
    """Import `vllm.parser.engine` without triggering heavy `vllm.__init__`."""
    try:
        from vllm.parser.engine import (
            events,
            incremental_lexer,
            parser_engine_config,
            streaming_parser_engine,
            token_id_scanner,
        )

        return (
            events,
            incremental_lexer,
            parser_engine_config,
            token_id_scanner,
            streaming_parser_engine,
        )
    except ModuleNotFoundError:
        pass

    # Lightweight namespace package registration for pure-stdlib parser engine.
    for pkg_name, pkg_path in (
        ("vllm", REPO_ROOT / "vllm"),
        ("vllm.parser", REPO_ROOT / "vllm" / "parser"),
        ("vllm.parser.engine", REPO_ROOT / "vllm" / "parser" / "engine"),
    ):
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = pkg

    loaded = []
    for mod_name in (
        "events",
        "incremental_lexer",
        "parser_engine_config",
        "token_id_scanner",
        "streaming_parser_engine",
    ):
        full_name = f"vllm.parser.engine.{mod_name}"
        if full_name in sys.modules:
            loaded.append(sys.modules[full_name])
            continue
        spec = importlib.util.spec_from_file_location(
            full_name, REPO_ROOT / "vllm" / "parser" / "engine" / f"{mod_name}.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        loaded.append(mod)
    return tuple(loaded)


def _load_marlin_generator():
    path = REPO_ROOT / "csrc" / "quantization" / "marlin" / "generate_kernels.py"
    spec = importlib.util.spec_from_file_location("marlin_generate_kernels", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    old_argv = sys.argv
    try:
        sys.argv = [str(path), "8.0"]
        spec.loader.exec_module(mod)
    finally:
        sys.argv = old_argv
    return mod


(
    _events,
    _incremental_lexer,
    _parser_engine_config,
    _token_id_scanner,
    _streaming_parser_engine,
) = _load_parser_engine_modules()
_marlin_gen = _load_marlin_generator()

EventType = _events.EventType
CONTENT_TERMINAL = _incremental_lexer.CONTENT_TERMINAL
IncrementalLexer = _incremental_lexer.IncrementalLexer
TerminalDef = _incremental_lexer.TerminalDef
ParserEngineConfig = _parser_engine_config.ParserEngineConfig
ParserState = _parser_engine_config.ParserState
ToolCallBodyCollection = _parser_engine_config.ToolCallBodyCollection
Transition = _parser_engine_config.Transition
StreamingParserEngine = _streaming_parser_engine.StreamingParserEngine
TokenIDScanner = _token_id_scanner.TokenIDScanner

settings.register_profile(
    "ci",
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "deep",
    max_examples=1500,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "ci"))


def _split_by_cuts(text: str, cuts: list[int]) -> list[str]:
    if not text:
        return [""]
    n = len(text)
    points = sorted({c % (n + 1) for c in cuts})
    chunks: list[str] = []
    prev = 0
    for pt in points:
        chunks.append(text[prev:pt])
        prev = pt
    chunks.append(text[prev:])
    return chunks


def _build_reasoning_and_tool_config(
    collection: ToolCallBodyCollection | None = None,
) -> ParserEngineConfig:
    return ParserEngineConfig(
        name="fuzz_reasoning_and_tools",
        terminals={
            "THINK_START": "<think>",
            "THINK_END": "</think>",
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        transitions={
            (ParserState.CONTENT, "THINK_START"): Transition(
                ParserState.REASONING, (EventType.REASONING_START,)
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT, (EventType.REASONING_END,)
            ),
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS, (EventType.TOOL_CALL_START,)
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.CONTENT, (EventType.TOOL_CALL_END,)
            ),
        },
        tool_call_body_collection=collection,
    )


def _collapse_events(events) -> list[tuple[EventType, int, str]]:
    """Merge adjacent chunk events of the same type and tool_index."""
    collapsed: list[tuple[EventType, int, str]] = []
    mergeable = {
        EventType.TEXT_CHUNK,
        EventType.REASONING_CHUNK,
        EventType.ARG_VALUE_CHUNK,
    }
    for ev in events:
        if (
            collapsed
            and ev.type in mergeable
            and collapsed[-1][0] == ev.type
            and collapsed[-1][1] == ev.tool_index
        ):
            prev_t, prev_idx, prev_val = collapsed[-1]
            collapsed[-1] = (prev_t, prev_idx, prev_val + ev.value)
        elif ev.type in mergeable and ev.value == "":
            continue
        else:
            collapsed.append((ev.type, ev.tool_index, ev.value))
    return collapsed


class _VocabTokenizer:
    """Minimal deterministic tokenizer for TokenIDScanner fuzzing."""

    def __init__(self, vocab: dict[str, int], special_tokens: list[str]) -> None:
        self._vocab = vocab
        self._id_to_text = {tid: tok for tok, tid in vocab.items()}
        self.all_special_tokens = list(special_tokens)
        self.all_special_ids = [vocab[t] for t in special_tokens]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._id_to_text.get(tid, "") for tid in token_ids)


# Strategy generating strings enriched with overlapping parser markers and JSON syntax.
_MARKER_ATOMS = st.sampled_from(
    [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool",
        "</tool",
        "<",
        ">",
        "{",
        "}",
        "[",
        "]",
        '"',
        "\\",
        ",",
        ";",
        ":",
        "\n",
        " ",
        '{"name": "f", "arguments": {"x": 1}}',
        '{"a": "nested } quote \\" here"}',
    ]
)
_STRUCTURED_TEXT = st.lists(
    st.one_of(
        _MARKER_ATOMS,
        st.text(
            alphabet=st.characters(blacklist_categories=("Cs",)),
            min_size=0,
            max_size=12,
        ),
    ),
    min_size=0,
    max_size=25,
).map("".join)


@given(
    text=_STRUCTURED_TEXT,
    cuts=st.lists(st.integers(min_value=0, max_value=500), min_size=0, max_size=30),
)
def test_fuzz_incremental_lexer_chunk_invariance(text: str, cuts: list[int]) -> None:
    """IncrementalLexer must be lossless and chunk-boundary invariant."""
    terminals = [
        TerminalDef("T_SHORT", "<tool"),
        TerminalDef("T_LONG", "<tool_call>"),
        TerminalDef("T_CLOSE", "</tool_call>"),
        TerminalDef("THINK_OPEN", "<think>"),
        TerminalDef("THINK_CLOSE", "</think>"),
    ]

    # Single-shot reference.
    ref_lexer = IncrementalLexer(terminals)
    ref_tokens = ref_lexer.feed(text) + ref_lexer.flush()
    assert "".join(tok.value for tok in ref_tokens) == text

    # Arbitrary streaming chunk split.
    stream_lexer = IncrementalLexer(terminals)
    chunks = _split_by_cuts(text, cuts)
    stream_tokens = []
    for chunk in chunks:
        if chunk:
            stream_tokens.extend(stream_lexer.feed(chunk, token_count=1))
    stream_tokens.extend(stream_lexer.flush())

    assert "".join(tok.value for tok in stream_tokens) == text
    assert sum(tok.token_count for tok in stream_tokens) == sum(1 for c in chunks if c)

    def _coalesce(toks):
        out = []
        for tok in toks:
            if (
                out
                and tok.terminal == CONTENT_TERMINAL
                and out[-1][0] == CONTENT_TERMINAL
            ):
                out[-1] = (CONTENT_TERMINAL, out[-1][1] + tok.value)
            elif tok.terminal == CONTENT_TERMINAL and tok.value == "":
                continue
            else:
                out.append((tok.terminal, tok.value))
        return out

    assert _coalesce(stream_tokens) == _coalesce(ref_tokens)


@pytest.mark.parametrize(
    "collection",
    [
        None,
        ToolCallBodyCollection.JSON_ARRAY,
        ToolCallBodyCollection.SEMICOLON_SEQUENCE,
    ],
)
@given(
    text=_STRUCTURED_TEXT,
    cuts=st.lists(st.integers(min_value=0, max_value=500), min_size=0, max_size=25),
)
def test_fuzz_streaming_parser_engine_chunk_parity(
    collection: ToolCallBodyCollection | None,
    text: str,
    cuts: list[int],
) -> None:
    """StreamingParserEngine must never crash and must match single-shot output."""
    cfg = _build_reasoning_and_tool_config(collection=collection)

    ref_engine = StreamingParserEngine(cfg, tokenizer=None)
    ref_events = ref_engine.parse_complete(text)

    stream_engine = StreamingParserEngine(cfg, tokenizer=None)
    stream_events = []
    for chunk in _split_by_cuts(text, cuts):
        if chunk:
            stream_events.extend(stream_engine.feed(chunk, []))
    stream_events.extend(stream_engine.finish())

    assert _collapse_events(stream_events) == _collapse_events(ref_events)

    # Verify reset() leaves zero cross-request state.
    stream_engine.reset()
    replay_events = stream_engine.feed(text, []) + stream_engine.finish()
    assert _collapse_events(replay_events) == _collapse_events(ref_events)


@given(
    token_seq=st.lists(st.integers(min_value=0, max_value=6), min_size=0, max_size=30),
    cuts=st.lists(st.integers(min_value=0, max_value=100), min_size=0, max_size=15),
)
def test_fuzz_token_id_scanner_and_engine(
    token_seq: list[int], cuts: list[int]
) -> None:
    """TokenIDScanner + StreamingParserEngine must handle arbitrary token streams."""
    vocab = {
        "<think>": 0,
        "</think>": 1,
        "<tool_call>": 2,
        "</tool_call>": 3,
        "<|drop|>": 4,
        "hello": 5,
        '{"a":1}': 6,
    }
    tokenizer = _VocabTokenizer(
        vocab, special_tokens=["<think>", "</think>", "<|drop|>"]
    )
    cfg = ParserEngineConfig(
        name="fuzz_token_ids",
        terminals={
            "THINK_START": "<think>",
            "THINK_END": "</think>",
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        token_id_terminals={
            "THINK_START": "<think>",
            "THINK_END": "</think>",
        },
        transitions={
            (ParserState.CONTENT, "THINK_START"): Transition(
                ParserState.REASONING, (EventType.REASONING_START,)
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT, (EventType.REASONING_END,)
            ),
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS, (EventType.TOOL_CALL_START,)
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.CONTENT, (EventType.TOOL_CALL_END,)
            ),
        },
    )

    full_text = tokenizer.decode(token_seq)
    ref_engine = StreamingParserEngine(cfg, tokenizer=tokenizer)
    ref_events = ref_engine.feed(full_text, token_seq) + ref_engine.finish()

    # Partition the token sequence at arbitrary boundaries.
    n = len(token_seq)
    points = sorted({c % (n + 1) for c in cuts}) if n else []
    stream_engine = StreamingParserEngine(cfg, tokenizer=tokenizer)
    stream_events = []
    prev = 0
    for pt in [*points, n]:
        sub_ids = token_seq[prev:pt]
        prev = pt
        if sub_ids:
            stream_events.extend(stream_engine.feed(tokenizer.decode(sub_ids), sub_ids))
    stream_events.extend(stream_engine.finish())

    assert _collapse_events(stream_events) == _collapse_events(ref_events)
    # Dropped special tokens must never leak into emitted text or reasoning.
    for ev in stream_events:
        assert "<|drop|>" not in ev.value


@given(raw=st.text(min_size=0, max_size=80))
def test_fuzz_marlin_dtype_filter_arbitrary_input(raw: str) -> None:
    """parse_dtype_filter must either return canonical pairs or raise ValueError."""
    try:
        parsed = _marlin_gen.parse_dtype_filter(raw)
    except ValueError:
        return
    if parsed is None:
        return
    valid_a = set(_marlin_gen._A_TYPE_ALIASES.values())
    valid_b = set(_marlin_gen._B_TYPE_ALIASES.values())
    for a_type, b_type in parsed:
        assert a_type is None or a_type in valid_a
        assert b_type in valid_b


@given(
    pairs=st.lists(
        st.tuples(
            st.one_of(
                st.none(),
                st.sampled_from(sorted(_marlin_gen._A_TYPE_ALIASES.keys())),
            ),
            st.sampled_from(sorted(_marlin_gen._B_TYPE_ALIASES.keys())),
        ),
        min_size=1,
        max_size=8,
    ),
    sep=st.sampled_from([",", ";", " , ", " ; "]),
)
def test_fuzz_marlin_dtype_filter_valid_specs(
    pairs: list[tuple[str | None, str]], sep: str
) -> None:
    """Valid Marlin dtype specs must parse cleanly and match expected pairs."""
    tokens = [f"{a}:{b}" if a is not None else b for a, b in pairs]
    spec = sep.join(tokens)
    parsed = _marlin_gen.parse_dtype_filter(spec)
    assert parsed is not None
    for a_alias, b_alias in pairs:
        b_canon = _marlin_gen._B_TYPE_ALIASES[b_alias]
        a_canon = _marlin_gen._A_TYPE_ALIASES[a_alias] if a_alias is not None else None
        assert (a_canon, b_canon) in parsed
