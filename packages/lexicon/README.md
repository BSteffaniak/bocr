# bocr_lexicon

Embedded English word list (SCOWL size 60, American + British, lowercased; see
`data/SCOWL-COPYRIGHT`) for OCR quality checks and dehyphenation.

```rust
assert!(bocr_lexicon::is_word("Lighthouse"));
assert!(!bocr_lexicon::is_word("1ighthouse"));
```
