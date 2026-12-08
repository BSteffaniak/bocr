# bocr_text

Page-to-book text reconstruction for bocr.

```rust
pub fn page_text(slot: &PageSlot) -> String;
pub fn reconstruct(book: &OrderedBook, title: &str, author: Option<&str>,
                   edits: &BTreeMap<PageKey, String>) -> BookText;
pub fn sentence_index_at(book: &BookText, anchor: TextAnchor) -> Option<usize>;
```

* **Coordinate space.** `page_text` is each fused line whitespace-normalized
  (ligatures `ﬁ`/`ﬂ`/... expanded, empty lines dropped) and joined by `\n`.
  Sentence anchors are a page key plus an offset in Unicode scalar values into
  that text, or into the user's edited text when `edits` has the page.
* **Dehyphenation** across line and page breaks: soft hyphens always join;
  `-`, `‐`, `‑`, `–`, `¬` join without the hyphen when the joined word is in
  the lexicon or the halves are not both words, and keep it for compounds
  (`well-known`, `mother-in-law`, `Anglo-Saxon`). Number ranges keep the dash;
  em dashes join closed (`said—and`).
* **Paragraphs** (text cues only; lines have no geometry): a line that ends a
  sentence and is shorter than 80% of the book's typical (80th-percentile)
  line ends its paragraph, as does a line ending in a closing quote followed
  by one starting with an opening quote (dialogue). A next line starting in
  lowercase vetoes the break. Paragraphs continue across page breaks unless
  the page's last line ends one; gaps and scene breaks always split.
* **Chapters**: at the top of a page, `Chapter 3`, `CHAPTER` + `III`,
  `Part One`, `Prologue`, bare numerals (`3`, `III`, `Twenty-One`, unless it
  equals the page label), optionally followed by a short Title-Case subtitle
  (`Chapter 3: The Storm`, `III. The Storm`); or a short Title-Case line when
  the previous page ended a paragraph. Text before the first heading is an
  untitled chapter.
* **Scene breaks**: lines made only of ornaments (`* * *`, `#`, `~`, `⁂`, ...).
* **Sentences**: UAX #29 boundaries, suppressed after abbreviations (`Mr.`,
  `Dr.`, `St.`, `e.g.`, ...), initials (`J. R.`), `p. 5`-style abbreviations
  before numbers, and before lowercase continuations (`“Stop!” he cried.`).
  Confidence is the mean of the contributing lines' confidences (edited lines
  count as 100).
