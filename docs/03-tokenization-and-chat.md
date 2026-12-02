# Tokenization and chat protocol

> Block on text to token ids and back: the tokenizer interface, byte-level BPE (GGUF models),
> SentencePiece (llama2.c) and unigram vocabularies (GGUF encoders), the model's chat protocol (its own chat template, rendered by a Jinja
> interpreter and probed for its control tokens), UTF-8 streaming, and text by Unicode data
> (properties, folding, word and sentence boundaries, sentence ends in a vocabulary).
> Code: `src/Engine/Llama3.Core/Tokenization`, `src/Engine/Llama3.Core/Protocol`,
> `src/Engine/Llama3.Core/Text`, `tools/unicode/generate.fsx`.

## 1. Interface

`ITokenizer`: `VocabSize`, `BosId`, `EosId`, `Encode text` (plain text; special-token markup inside
the text is never interpreted), `Decode(previous, token)` (raw bytes of a token after another,
which may split a UTF-8 sequence), `TryGetSpecial literal` (id of a special token such as
`<|im_start|>`), `Kind token` (`TokenKind`: Normal, Unknown, Control, UserDefined, Unused, Byte) and
`TokenText token`.

## 2. Byte-level BPE (`BpeTokenizer.fs`)

Built from GGUF metadata by `BpeTokenizer.FromGguf`: `tokenizer.ggml.model` must be `gpt2`;
`tokens`, `token_type`, `merges`, `pre`, `bos_token_id`, `eos_token_id` are read; a BOS or EOS
id outside the vocabulary is no token. Every one of the 256 byte
symbols must be in the vocabulary.

### Pre-tokenization

`PreTokenizers.forName` maps `tokenizer.ggml.pre` (`default` when the key is absent) to a cascade
of regular expressions, as llama.cpp does:

| `pre` | Patterns | Merges |
|---|---|---|
| `qwen2`, `deepseek-r1-qwen` | Qwen2 pattern | applied |
| `llama3`, `llama-v3`, `llama-bpe`, `falcon3` | Llama 3 pattern | `ignore_merges`: a word already in the vocabulary is one token |
| `gpt-2`, `gpt2`, `phi-2` | GPT-2 pattern | applied |
| `gpt-4o`, `llama4`, `kanana2`, `talkie` | o200k pattern (cased words with marks and a contraction in any case, digit runs of up to three, punctuation runs with trailing newlines and slashes) | applied |
| `inkling2` | o200k pattern | `ignore_merges` |
| `smollm`, `starcoder`, `refact`, `command-r`, `codeshell`, `exaone`, `minerva-7b` | single digits, then GPT-2 | applied |
| `default` | punctuation, GPT-2, digit runs, three-digit groups | applied |

Any other value is rejected (`NotSupportedException`) rather than tokenized wrongly. The o200k
pattern is the one of the models' own tokenizer (Hugging Face `tokenizer.json`), which is the
reference; llama.cpp approximates its cased classes with ASCII ranges ("a letter or mark that is not
a-z", "... not A-Z"), which splits runs of non-ASCII capitals differently (a Greek capital delta
before `EL`).

.NET regular expressions see UTF-16 code units, so a supplementary-plane character (emoji, CJK
extension B, mathematical letters) would be two surrogates matching neither `\p{L}` nor `\p{N}`.
The splitter replaces each such character with a one-character representative of its own general
category in a shadow string (the first non-ASCII character of the Basic Multilingual Plane with
that category in the runtime's tables, the ones the regexes read; a lone surrogate takes the
category of U+FFFD, which UTF-8 carries it as), matches there, and maps the piece boundaries back:
the result has the code-point semantics of the models' tokenizers, cased letter classes and marks
included, and no ASCII class (`[0-9]`, `'[sS]`) ever matches a supplementary character.

### Merging

Each piece is encoded byte-level and merged with a priority queue keyed by `(merge rank, position)`
(O(n log n) per piece instead of rescanning). Words up to 32 characters are cached in a concurrent
dictionary. `EncodeWithSpecials` encodes text in which special-token literals are meant as control
tokens (templates); `Encode` never does that, so user text can never become control tokens.

## 3. SentencePiece (`SentencePieceTokenizer.fs`)

The llama2.c `tokenizer.bin` format: pieces with scores, byte fallback (ids 3 to 258 are the
bytes), BOS 1, EOS 2. `Load path vocab` reads a file and `Parse bytes vocab` its bytes; only the
first `vocab` pieces (the checkpoint's vocabulary size) are used.

Encoding gives exactly the ids of the llama2.c reference algorithm, so they match `llama3.cu`: a
dummy-prefix space, one piece per UTF-8 character of at most 4 bytes (or its bytes one by one),
then repeatedly the adjacent pair whose concatenation is a piece with the highest score, the
leftmost on ties, while one scores above -1e10. A piece string present more than once means its
first id. It gets those ids in O(n log n) instead of the reference's O(n^2) rescans:

- an open-addressing table of pieces (linear probing, first id kept) on a polynomial hash modulo
  the Mersenne prime 2^61 - 1 with a base drawn at random per process, and a table of merges (left
  id, right id) -> merged id, so a merge is one probe of a 64-bit key. The merge table is built at
  load by cutting every piece at every byte, the hashes of each prefix and suffix coming in O(1)
  from the piece's prefix hashes (linear in the piece's length; the random base keeps inputs built
  to collide out); when the empty string is a piece, it merges with every piece into that piece;
- a priority queue of merge candidates over a linked list of symbols, keyed by one `uint64`: the
  score's IEEE bits made monotonic and inverted (highest first, -0.0 equal to +0.0), then the left
  symbol's original index (merges never reorder symbols, so ties go to the leftmost pair); a
  candidate whose symbols changed or went away since it was queued is skipped when it surfaces;
- working memory rented from the shared pools for each call and returned, so a long text holds
  nothing afterwards: in steady state encoding allocates only its result.

### Unigram vocabularies (`UnigramTokenizer.fs`)

`UnigramTokenizer.FromGguf gguf` reads a SentencePiece unigram vocabulary from GGUF
(`tokenizer.ggml.model` "t5": bge-m3 and other XLM-RoBERTa and T5 conversions) and gives the ids
llama.cpp gives for plain text (no special-token parsing). Pieces, scores (`tokenizer.ggml.scores`)
and kinds (`token_type`) come from the file; the unknown token (`unknown_token_id`) is required, BOS
and EOS are optional, and every id must be in the vocabulary (a negative id or one past
`Int32.MaxValue`, such as -1 or 0xFFFFFFFF, or a key of another type, is none: such a BOS or EOS is
absent and such an unknown missing). `add_space_prefix` and `remove_extra_whitespaces` default to
false, as llama.cpp reads them. A vocabulary without normal pieces is refused. A piece text present
twice means its last id, as llama.cpp's trie keeps it.

Encoding (`EncodeIds`) has three steps, as llama.cpp's:

1. The text's UTF-8 bytes are split at the user-defined pieces: the longest pieces first (equal
   lengths by id), each at its leftmost occurrences in the text not yet split off, by a vectorized
   search per piece (O(user-defined pieces x bytes)). A found piece is its own token.
2. Each fragment left is normalized on its own (`Normalize` normalizes a text as one fragment),
   walking its bytes:
   - a prefix of a user-defined piece (as far as their byte trie goes, a whole piece or not) is
     kept as it is;
   - otherwise the longest key of the precompiled character map (`precompiled_charsmap`: a u32
     size, the XOR-compressed compact double array of the keys, then the NUL-terminated
     replacements; the last one may end at the end of the data, and at least one byte of
     strings is required) is replaced by its string, which is not normalized again; a lookup
     outside the array or a replacement outside the strings raises `InvalidDataException`;
   - otherwise one UTF-8 sequence is copied, its length read from the lead byte's high nibble
     (llama.cpp's table, packed in one 64-bit constant); a byte that starts none (left by a key
     that was part of a sequence) becomes U+FFFD;
   - spaces become U+2581: with `remove_extra_whitespaces`, spaces are dropped and each word
     starts with one U+2581; without it, every space is a U+2581 and `add_space_prefix` puts one
     U+2581 before the fragment's first word.
3. A Viterbi pass over the normalized fragment, one UTF-8 sequence at a time: from each position,
   every normal, user-defined or unused piece found in a byte trie (CSR children with binary
   search, a direct 256-entry root) extends the best score of the position it ends at (sums in
   double precision; a user-defined piece scores 0); a code point no piece equals as a whole gets
   the unknown token, scored as the lowest normal score minus 10 (computed in single precision,
   as llama.cpp computes it). The path is read back from the end and unknown tokens in a row
   become one.

Decoding gives a normal piece's text with U+2581 as a space, a user-defined piece's text as it is
(llama.cpp's `token_to_piece`), and nothing for other kinds; `TryGetSpecial` finds control and
user-defined pieces by text (the last of two equal texts).

## 4. Chat protocol (`Protocol/`)

The conversation format comes from the model itself: the Jinja source in
`tokenizer.chat_template` is rendered exactly, the way Hugging Face's `apply_chat_template` renders
it, and nothing about a model family is written in the code.

### Jinja interpreter (`JinjaValue.fs`, `JinjaSyntax.fs`, `PyString.fs`, `JinjaOperations.fs`, `JinjaFilters.fs`, `JinjaRuntime.fs`)

`JinjaValue.fs` holds the values, `JinjaSyntax.fs` the lexer and parser, `PyString.fs` Python's
string methods over provenance-tracking strings, `JinjaOperations.fs` the operations on values
(arguments, indexing and slicing, attributes and methods, formatting, operators), `JinjaFilters.fs`
the tests and filters, all stateless, and `JinjaRuntime.fs` the template: scopes, evaluation and
statements. `Template.Parse` lexes and parses once; `Render(variables, now)` evaluates
(thread-safe). The environment is Hugging Face's: `trim_blocks` and `lstrip_blocks` on,
`keep_trailing_newline` off (one trailing newline dropped, `\r\n` and `\r` normalized), loop
controls (`break`, `continue`), an immutable sandbox (lists and dicts cannot be mutated; only
`namespace` attributes are assigned), `tojson` as `json.dumps` with `ensure_ascii` off (no HTML
escaping; with it on, DEL and every non-ASCII character are escaped), and the globals
`raise_exception` and `strftime_now`.

- **Syntax:** output, statement and comment tags with `-` and `+` whitespace control, raw blocks
  (the newline after `{% raw %}` is kept), `if`/`elif`/`else`, `for` (tuple targets, an `if` filter,
  `else`, a fresh scope per iteration, the `loop` object with `index`, `index0`, `revindex`,
  `revindex0`, `first`, `last`, `length`, `previtem`, `nextitem`, `cycle`, `changed`), `set` (names,
  `ns.attribute`, tuples, block form), `macro` with defaults and keyword arguments (unknown ones are
  an error), `filter` and `with` blocks, `generation` blocks (rendered as is). Expressions follow
  Jinja2's precedence: conditional expressions, `or`, `and`, `not`, comparison chains with `in` and
  `not in`, `+ -`, `~`, `* / // %`, `**`, unary signs, filters and tests (with arguments, with or
  without parentheses), attribute, item and slice access, calls, list, tuple and dict literals;
  integer literals in decimal, `0x`, `0o` and `0b` with single `_` separators (between digits, or
  after the prefix): a prefixed literal ends at the first character that is no digit of its base
  (`0b0else` is `0b0 else`), a prefix with no such digit is `0` and a name (`0or 1` is `0 or 1`),
  and a decimal with a leading zero is zero or invalid.
- **Values** (`Value`) follow Python: `Undefined` (prints nothing, false, empty when iterated, an
  error when used further), `Null`, `Bool`, `Int`, `Float` (printed with Python's shortest repr),
  `Str`, `PyList`, `PyTuple` (printed `(a, b)`, never equal to a list), `Dict` (insertion-ordered,
  keyed by any hashable value with Python's equality and hashing, so `1`, `1.0` and `True` are one
  key), `Namespace` (not iterable, printed `<Namespace {...}>`), `Function`. Equality, ordering,
  truthiness, `%` and `//` semantics, string indexing by code point, `round` (exact binary value,
  half to even; an int stays an int), printf-style `%` formatting (flags, width, precision,
  `s r a d i u x X o c f F e E g G`) and `sameas` on small integers match CPython. `Int` is 64-bit:
  where Python would grow a big integer (a literal in any base, a product, a repetition count, an
  indent), rendering fails instead of wrapping. `sort` and `dictsort` are stable, reversed or not.
  `int` follows jinja2: a text is read as Python's `int(text, base)` (whitespace, a sign, bases 0
  and 2 to 36 with their prefixes, single underscores between digits), then as `int(float(text))`
  (Python's float syntax, underscores included), else the default; `int` of an infinite float
  fails. `float` reads Python's float syntax. Both first transform the text as CPython does:
  decimal digits of every script become ASCII digits (by the build's Unicode data), other
  non-ASCII whitespace a space, anything else non-ASCII no number, and only ASCII whitespace is
  stripped.
- **Filters:** `abs`, `attr`, `capitalize`, `center`, `count`/`length`, `default`/`d`, `dictsort`,
  `escape`/`e`, `first`, `last`, `float` (`inf` and `nan` included), `int`, `items`, `join`,
  `list`, `lower`, `upper`, `title` (Jinja2's word splitting), `map`, `max`, `min`, `select`,
  `reject`, `selectattr`, `rejectattr`, `replace`, `reverse`, `round`, `safe`, `sort`, `string`,
  `sum`, `tojson` (`ensure_ascii`, `indent` as a count or a string, `separators`, `sort_keys`),
  `trim`, `truncate`, `unique`, `wordcount`, `indent` (Jinja2's algorithm, `first` and `blank`),
  `format`, `pprint`. **Tests:** `defined`, `undefined`, `none`, `boolean`, `true`, `false`,
  `integer`, `float`, `number`, `string`, `mapping`, `iterable`, `sequence`, `callable`, `sameas`,
  the comparison tests, `in`, `odd`, `even`, `divisibleby`, `lower`, `upper`. **Methods:** Python's
  `str` methods templates use (`strip` family, `split`/`rsplit`/`splitlines`,
  `partition`/`rpartition`, `startswith`/`endswith` with Python's start/end rules and tuples,
  `find`/`index` family, `count`, `replace`, `join`, case mapping, `removeprefix`/`removesuffix`,
  padding with a one-character fill, `is*` predicates, `format`), `dict`
  `items`/`keys`/`values`/`get`/`copy`, `list` `count`/`index`. **Globals:** `range` (at most
  100000 items, as Jinja2's sandbox), `namespace`, `dict`, `raise_exception`, `strftime_now`
  (C-locale `strftime` of the render's local time, `%-d` style unpadded fields included).
- **Hostile templates:** expressions and blocks nest at most 256 deep when parsed, macro calls at
  most 256 deep, and values at most 256 deep when compared, hashed, printed or serialized (a
  namespace can hold itself); evaluation and every recursive parsing path check the remaining stack,
  so limits that compound fail cleanly; strings are built in linear time. Every parse or render
  failure is a `TemplateException`.

**Provenance.** Every string is a `JString`: its text plus the ranges that came from message data.
Concatenation, slicing, `strip`, `split`, `partition`, `replace`, `join`, padding and case mapping
keep exact ranges; dictionary keys and namespace names keep theirs; any other derived text (JSON,
`repr`, printf and `str.format` fields, `strftime_now`, `escape`) is data when any of its inputs,
formatting arguments included, was. Rendered output keeps the ranges (`JStringBuilder`).

### `ModelProtocol` (`ModelProtocol.fs`)

`ModelProtocol.Create(source, tokenizer, constants)` parses the template and probes it;
`ModelLoader.chatProtocol` builds it for a GGUF model with the special-token texts Hugging Face
passes to every template (`bos_token`, `eos_token`, `unk_token`, `pad_token`).

- `Render(messages, options)` renders `ChatMessage`s (`Role`, `Content`, `Reasoning`, `ToolCalls`
  with JSON arguments) as the template's `messages` (`content`, `reasoning_content`, `tool_calls`
  in Hugging Face's shape), with `add_generation_prompt`, `tools` (parsed JSON schemas, or none),
  `documents` (none) and `enable_thinking` when given (`RenderOptions`; `Now` is the time the
  template's `strftime_now` reports). Message content, reasoning, tool names, arguments and schemas
  are data.
- `Parts` turns the rendered text into `PromptPart`s: template text is scanned for the texts of
  control and user-defined tokens (longest match), data never is, and adjacent text (template and
  data) stays together so the tokenizer sees it as one string. `Encode` returns the ids. Message
  content can therefore never produce a control token, whatever it contains.
- **Discovery by sentinels.** At creation the template is rendered with private-use sentinel strings
  as messages. The assistant turn's header is the generation prompt's tokens that also open an
  assistant turn in the history (read from an assistant turn that is not the last one, since
  templates render the last turn differently); a token only the generation prompt writes, such as a
  reasoning opener, is not the header; the generation prompt is what follows the user turn when it
  is asked for. A user turn ends, in a rendering that goes on after it, where the rendering stops
  agreeing with how a last user turn ends (never inside a special token: a template may close the
  conversation differently when nothing follows, as one that writes EOS then). What the model itself
  writes in its turn is read from the renderings of a user turn followed by an assistant turn, after
  the user turn and without the header. Spans of the turn are framed (`Frame`: an `Open` and a
  `Close` sequence of control or user-defined tokens), which covers both a bare answer between
  reasoning tags and turns made of messages, each with its own header, content kind and end (a
  template with no generation prompt, whose model writes its own headers).
  - `EndOfTurn` and the answer's closing frame: of the special tokens after the last assistant
    message, those it shares with the end of a user message close a message (the closing frame),
    and the first one after them ends the turn; when the turn ends as a message does, the first one
    ends it.
  - `Answer`: the special tokens the model writes before its content in an assistant turn of the
    history (empty for most templates), and the closing frame above; empty when the closing would
    hold the end of turn or text stands between a frame's tokens (it could never be read as one).
  - `Reasoning`: the special tokens the model writes before a sentinel `reasoning_content`, and those
    between it and the content without the answer's opening frame, with only whitespace on both
    sides of the sentinel and between a frame's tokens; None when either side is empty, the two are
    equal, the opening is the answer's, or a frame holds a token only a user turn writes or the end
    of turn.
  - `Structural`: the tokens of a user turn and the header, but none the model writes inside its own
    turn (whether or not they form a frame), and the end of turn; they never delimit a span of the
    output, and a model that writes one has finished its turn.
  - `GenerationPromptBound`: the UTF-8 length of the longest generation prompt (with
    `enable_thinking` absent, true or false), a bound on its tokens (every token of a byte-level
    BPE vocabulary, the kind chat models load, holds at least one byte).
  - `ToolCall`: the outermost pair, around a sentinel tool-call name, of tokens that appear only when
    the assistant turn holds a call and are neither structure nor frames.
  - `ThinkingToggle`: whether `enable_thinking` changes the generation prompt.

  `Mentioned` holds the control and user-defined tokens the template source writes literally. Each
  is None (or empty) when the template renders no such tokens; a probe the template rejects yields
  None.
  A template that fails to parse leaves the model without a protocol and reports why
  (`ProtocolError`).
- **Reading frames** (`FrameReader`): the model's output (and a prompt) is read token by token
  against the frames. A special token that could begin or continue a frame is held; held tokens that
  complete a frame report it (`FrameEvent`: opens or closes the reasoning or the answer; a sequence
  that closes both closes the one the output is in) and are dropped, since the template writes them
  again when the turn is rendered; tokens that cannot be part of one are output in order, the
  longest frame they begin with applied first. A frame that a longer one extends waits for the next
  token; `Flush` settles what is held at the end. Nothing is allocated per token. Frames are read
  as the template writes them: a model that writes text between a frame's tokens (a name after a
  message header, as Inkling's tool calls do) produces no frame there, and those tokens stay in the
  text as markup.
- **Markup written by the model.** `ChatMessage.ContentMarkup` and `ReasoningMarkup` are character
  ranges the model itself wrote as control or user-defined tokens (the decode loop records them);
  they render as template text, so those tokens come back as the same tokens. Callers set them only
  for text the model produced.

## 5. UTF-8 streaming

`Utf8StreamDecoder` reassembles text from token bytes across token boundaries (`Push` returns only
complete characters; `Flush` emits what is left at the end, with replacement characters for an
incomplete sequence). The SentencePiece decoder drops lone ASCII control bytes other than
whitespace, as `llama3.cu`'s `safe_printf` does, but keeps bytes >= 0x80 so UTF-8 is reassembled
(the original turned them into Latin-1 or dropped them).

## 6. Text by Unicode data (`Text/`)

The engine reads text by this build's own Unicode data, the same on every machine: the runtime's
tables are of another Unicode version, and in invariant globalization mode (the build's setting)
it does not normalize at all. `UnicodeData.fs` is generated by `tools/unicode/generate.fsx` from a
Unicode Character Database directory (`dotnet fsi tools/unicode/generate.fsx /usr/share/unicode/ucd`
from the repository root) and is not edited by hand; the generator also writes the ASCII copies of
the UAX #29 conformance tests under `tests/CpuTests/data/ucd/`. `Unicode.Version` names the
version (18.0.0). The tokenizers do not use this data: their pre-tokenizers use the runtime's
classes, which is why the token view key carries the runtime's version (block 13).

### Properties (`Unicode.fs`)

One packed record per code point: Word_Break, Sentence_Break, General_Category, Script, and the
flags Sentence_Terminal, Extended_Pictographic, White_Space, Quotation_Mark,
Default_Ignorable_Code_Point, "changes under folding" and "a mark folding keeps whose combining
class is not 0". The distinct records are stored once and reached through two stages
(a block id per 256 code points, then a record index per code point in deduplicated blocks): a
lookup is two array reads and a shift. `Unicode.wordBreak`, `sentenceBreak`, `generalCategory`,
`script` (a `ScriptId` with its long name), `isSentenceTerminal`, `isExtendedPictographic`,
`isWhiteSpace`, `isQuotationMark`, `isDefaultIgnorable` and `isLetterOrNumber` take any code point
(surrogates included) and refuse values outside 0 to 0x10FFFF.

### Folding

`Unicode.fold` gives the form texts are compared in, without regard to case, accents or
compatibility forms: each code point's compatibility decomposition (NFKD), full case folding
(statuses C and F), decomposition again, nonspacing marks dropped, then canonical ordering of the
marks that are kept with a nonzero combining class (spacing viramas, musical and ideographic tone
marks: a stable sort of each run by class). Hangul syllables decompose algorithmically into their
conjoining jamo; the other changes are a table of code points and their folded forms, searched
only for code points whose record says they change. A lone surrogate becomes U+FFFD, so a mark
dropped between two halves never joins them. Folding is idempotent on any string and its output
holds no nonspacing mark; it works in a buffer from the shared pool.

### Boundaries (`Segmentation.fs`)

`Segmentation.wordBoundaries` and `sentenceBoundaries` follow the rules of UAX #29 of the data's
version (WB1 to WB999, SB1 to SB998) and give UTF-16 offsets from 0 to the length (none for an empty
text). Each is O(n): one forward pass resolves what rule WB4/SB5 absorbs (a character other than a
line break, or a paragraph separator, absorbs the Extend, Format and ZWJ after it), one backward
pass the next unabsorbed character, forward state the parity of regional indicators and whether a
"SATerm Close* Sp*" ends at each character, and one backward pass the first character that ends
rule SB8's lookahead. Their working arrays come from the shared pool; a call allocates its result. `Segmentation.words` gives the segments that hold a letter or a number
(ideographs one by one, as UAX #29 has them); `sentences` gives every segment.

### Sentence ends (`SentenceEnds`)

A token's text ends a sentence when it holds a line or paragraph break (Sentence_Break CR, LF or
Sep), or when its last character other than Close, quotation marks, closing and final punctuation
and white space is a Sentence_Terminal. `SentenceEnds.ofVocabulary tokenizer` gives one bit per
token, set for the normal and byte tokens whose bytes are whole UTF-8 text that ends a sentence (a
SentencePiece vocabulary has its newline only as the byte token `<0x0A>`; control tokens never
are); `isEnd` reads it.
