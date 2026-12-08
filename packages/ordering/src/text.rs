//! Text normalization, shingling, hashing and string similarity helpers.

/// Number of MinHash functions per fingerprint.
pub const MINHASH_SIZE: usize = 64;

/// Rows per LSH band (`MINHASH_SIZE / LSH_ROWS` bands).
pub const LSH_ROWS: usize = 2;

/// `SplitMix64` finalizer: a fast, well-mixing 64-bit permutation.
#[must_use]
pub const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic seeds for the MinHash functions.
const SEEDS: [u64; MINHASH_SIZE] = {
    let mut seeds = [0_u64; MINHASH_SIZE];
    let mut i = 0;
    while i < MINHASH_SIZE {
        seeds[i] = mix64(0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(i as u64 + 1));
        i += 1;
    }
    seeds
};

/// FNV-1a over the bytes of `text`, finalized with [`mix64`].
#[cfg(test)]
#[must_use]
pub fn hash_str(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    mix64(hash)
}

/// Lowercased alphanumeric-only form of one token (may be empty).
#[must_use]
pub fn normalize_token(token: &str) -> String {
    token
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Normalized (lowercase, alphanumeric) words of `text`, empty tokens dropped.
#[must_use]
pub fn normalized_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(normalize_token)
        .filter(|word| !word.is_empty())
        .collect()
}

/// Hash of the normalized (lowercase alphanumeric) form of `token`, or `None`
/// when nothing remains. Equal to `hash_str(&normalize_token(token))` without
/// allocating.
#[must_use]
pub fn token_hash(token: &str) -> Option<u64> {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut any = false;
    if token.is_ascii() {
        for byte in token.bytes().filter(u8::is_ascii_alphanumeric) {
            hash ^= u64::from(byte.to_ascii_lowercase());
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            any = true;
        }
        return any.then(|| mix64(hash));
    }
    let mut buffer = [0_u8; 4];
    for c in token.chars().filter(|c| c.is_alphanumeric()) {
        for lower in c.to_lowercase() {
            for byte in lower.encode_utf8(&mut buffer).bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            any = true;
        }
    }
    any.then(|| mix64(hash))
}

/// Typo-tolerant key of a token whose [`token_hash`] is `hash`: the
/// normalized length (6 bits) and 29-bit hashes of the first and the second
/// half of its normalized characters. Two tokens are [`fuzzy_equal`] when
/// the lengths match and one half does, so one substituted character (the
/// common OCR error) is tolerated in words of four or more characters;
/// shorter words must match exactly.
#[must_use]
pub fn fuzzy_key(token: &str, hash: u64) -> u64 {
    let chars = || {
        token
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .map(|c| u64::from(u32::from(c)))
    };
    let length = chars().count();
    let half = length / 2;
    let first = chars().take(half).fold(FNV_OFFSET, fnv_step);
    let second = chars().skip(half).fold(FNV_OFFSET, fnv_step);
    pack_fuzzy(length, hash, first, second)
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

const fn fnv_step(value: u64, unit: u64) -> u64 {
    (value ^ unit).wrapping_mul(0x0000_0100_0000_01b3)
}

fn pack_fuzzy(length: usize, hash: u64, first: u64, second: u64) -> u64 {
    const MASK: u64 = (1 << 29) - 1;
    let (first, second) = if length <= 3 {
        (hash & MASK, hash & MASK)
    } else {
        (mix64(first) & MASK, mix64(second) & MASK)
    };
    let length = u64::try_from(length.min(63)).unwrap_or(63);
    (length << 58) | (first << 29) | second
}

/// [`token_hash`] and [`fuzzy_key`] of `token` (one pass for short ASCII
/// tokens), or `None` when nothing remains.
#[must_use]
pub fn token_keys(token: &str) -> Option<(u64, u64)> {
    let mut buffer = [0_u8; 48];
    if token.is_ascii() && token.len() <= buffer.len() {
        let mut length = 0;
        for byte in token.bytes().filter(u8::is_ascii_alphanumeric) {
            buffer[length] = byte.to_ascii_lowercase();
            length += 1;
        }
        if length == 0 {
            return None;
        }
        let fold = |bytes: &[u8]| {
            bytes
                .iter()
                .fold(FNV_OFFSET, |value, byte| fnv_step(value, u64::from(*byte)))
        };
        let hash = mix64(fold(&buffer[..length]));
        let half = length / 2;
        let key = pack_fuzzy(
            length,
            hash,
            fold(&buffer[..half]),
            fold(&buffer[half..length]),
        );
        return Some((hash, key));
    }
    token_hash(token).map(|hash| (hash, fuzzy_key(token, hash)))
}

/// Whether two [`fuzzy_key`]s may be the same word read with at most one
/// substituted character.
#[must_use]
pub const fn fuzzy_equal(a: u64, b: u64) -> bool {
    const MASK: u64 = (1 << 29) - 1;
    a >> 58 == b >> 58 && ((a >> 29) & MASK == (b >> 29) & MASK || a & MASK == b & MASK)
}

/// Sorted, deduplicated hashes of the word `k`-shingles of `words`. Texts
/// shorter than `k` words have no shingles.
#[must_use]
pub fn shingles(word_hashes: &[u64], k: usize) -> Vec<u64> {
    let mut out: Vec<u64> = word_hashes
        .windows(k)
        .map(|window| {
            mix64(window.iter().fold(0x51_7cc1_b727_220a_u64, |acc, hash| {
                (acc.rotate_left(23) ^ hash).wrapping_mul(0x2127_599b_f432_5c37)
            }))
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// MinHash signature of a non-empty shingle set, computed by one-permutation
/// hashing: each (already well-mixed) shingle hash falls into one of
/// [`MINHASH_SIZE`] bins by its low bits and each bin keeps its minimum.
/// Empty bins borrow from the next non-empty bin (rotation densification), so
/// signatures stay comparable. Two sets agree on a bin with probability
/// ≈ their Jaccard similarity.
#[must_use]
pub fn minhash(shingles: &[u64]) -> Vec<u64> {
    const BITS: u32 = MINHASH_SIZE.trailing_zeros();
    let mut signature = vec![u64::MAX; MINHASH_SIZE];
    for shingle in shingles {
        let hash = mix64(shingle ^ SEEDS[0]);
        #[allow(clippy::cast_possible_truncation)] // Masked to < MINHASH_SIZE.
        let bin = (hash & (MINHASH_SIZE as u64 - 1)) as usize;
        signature[bin] = signature[bin].min(hash >> BITS);
    }
    if signature.iter().all(|value| *value == u64::MAX) {
        return signature;
    }
    let filled = signature.clone();
    for (bin, slot) in signature.iter_mut().enumerate() {
        if *slot == u64::MAX {
            let (distance, value) = (1..MINHASH_SIZE)
                .map(|step| (step, filled[(bin + step) % MINHASH_SIZE]))
                .find(|(_, value)| *value != u64::MAX)
                .unwrap_or((0, 0));
            *slot = mix64(value ^ SEEDS[distance]);
        }
    }
    signature
}

/// Size of the intersection of two sorted, deduplicated sets.
#[must_use]
pub fn intersection(a: &[u64], b: &[u64]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

/// Exact Jaccard similarity of two sorted, deduplicated sets (0 when both are
/// empty).
#[must_use]
pub fn jaccard(a: &[u64], b: &[u64]) -> f32 {
    let common = intersection(a, b);
    let union = a.len() + b.len() - common;
    if union == 0 {
        0.0
    } else {
        ratio(common, union)
    }
}

/// `|a ∩ b| / min(|a|, |b|)` (0 when either is empty).
#[must_use]
pub fn containment(a: &[u64], b: &[u64]) -> f32 {
    let smaller = a.len().min(b.len());
    if smaller == 0 {
        0.0
    } else {
        ratio(intersection(a, b), smaller)
    }
}

/// `numerator / denominator` as `f32` for small counts.
#[must_use]
#[allow(clippy::cast_precision_loss)] // Counts are far below 2^24.
pub fn ratio(numerator: usize, denominator: usize) -> f32 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f32 / denominator as f32
    }
}

/// Normalized Levenshtein similarity `1 - distance / max_len` over chars of
/// the normalized words of `a` and `b` joined by spaces (1 when both empty).
#[must_use]
pub fn edit_similarity(a: &str, b: &str) -> f32 {
    let a: Vec<char> = normalized_words(a).join(" ").chars().collect();
    let b: Vec<char> = normalized_words(b).join(" ").chars().collect();
    let longest = a.len().max(b.len());
    if longest == 0 {
        return 1.0;
    }
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let substitution = diagonal + usize::from(ca != cb);
            diagonal = row[j + 1];
            row[j + 1] = substitution.min(row[j] + 1).min(row[j + 1] + 1);
        }
    }
    1.0 - ratio(row[b.len()], longest)
}

/// Sorted multiset of character-trigram hashes of the normalized line, used
/// for fast approximate line similarity.
#[must_use]
pub fn trigrams(line: &str) -> Vec<u32> {
    let mut chars: Vec<char> = Vec::with_capacity(line.len());
    for token in line.split_whitespace() {
        let start = chars.len();
        if start > 0 {
            chars.push(' ');
        }
        let before = chars.len();
        chars.extend(
            token
                .chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase),
        );
        if chars.len() == before {
            chars.truncate(start);
        }
    }
    let mut out: Vec<u32> = if chars.len() < 3 {
        if chars.is_empty() {
            Vec::new()
        } else {
            vec![fold_chars(&chars)]
        }
    } else {
        chars.windows(3).map(fold_chars).collect()
    };
    out.sort_unstable();
    out
}

fn fold_chars(chars: &[char]) -> u32 {
    chars.iter().fold(0x811c_9dc5_u32, |acc, c| {
        (acc ^ u32::from(*c)).wrapping_mul(0x0100_0193)
    })
}

/// Dice coefficient of two sorted trigram multisets (1 when both empty).
#[must_use]
pub fn dice(a: &[u32], b: &[u32]) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let (mut i, mut j, mut common) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                common += 1;
                i += 1;
                j += 1;
            }
        }
    }
    ratio(2 * common, a.len() + b.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_words() {
        assert_eq!(
            normalized_words("The cat's  \"Hat\", 42!"),
            vec!["the", "cats", "hat", "42"]
        );
    }

    #[test]
    fn jaccard_and_containment() {
        let a = [1, 2, 3, 4];
        let b = [3, 4, 5, 6];
        assert!((jaccard(&a, &b) - 1.0 / 3.0).abs() < 1e-6);
        assert!((containment(&a, &[3, 4]) - 1.0).abs() < 1e-6);
        assert!(jaccard(&[], &[]).abs() < f32::EPSILON);
    }

    #[test]
    fn edit_similarity_tolerates_noise() {
        assert!(edit_similarity("THE SILENT HARBOR", "THE S1LENT HARB0R") > 0.8);
        assert!(edit_similarity("Chapter One", "A different header") < 0.5);
    }

    #[test]
    fn dice_line_similarity() {
        let a = trigrams("the quick brown fox jumps over the lazy dog");
        let b = trigrams("the qu1ck brown fox jumps ovcr the lazy dog");
        let c = trigrams("completely different words appear on this line");
        assert!(dice(&a, &b) > 0.7);
        assert!(dice(&a, &c) < 0.3);
    }

    #[test]
    fn token_hash_matches_normalized_hash() {
        for token in ["The", "cat's", "\"Hat\",", "42!", "Ünïcode"] {
            assert_eq!(token_hash(token), Some(hash_str(&normalize_token(token))));
        }
        assert_eq!(token_hash("--"), None);
    }

    #[test]
    fn fuzzy_keys_tolerate_one_substitution() {
        let key = |token: &str| fuzzy_key(token, token_hash(token).unwrap());
        assert!(fuzzy_equal(key("harbor"), key("Harb0r")));
        assert!(fuzzy_equal(key("lighthouse"), key("1ighthouse")));
        assert!(!fuzzy_equal(key("harbor"), key("hxrbxr")));
        assert!(!fuzzy_equal(key("harbor"), key("harbors")));
        assert!(!fuzzy_equal(key("the"), key("thc")));
        assert!(fuzzy_equal(key("the"), key("The")));
        for token in ["Harbor,", "lighthouse", "the", "\"Hat\",", "Ünïcode", "--"] {
            assert_eq!(
                token_keys(token),
                token_hash(token).map(|hash| (hash, fuzzy_key(token, hash)))
            );
        }
    }

    #[test]
    fn minhash_is_deterministic() {
        let words: Vec<u64> = (0..20_u64).map(mix64).collect();
        let set = shingles(&words, 5);
        assert_eq!(set.len(), 16);
        assert_eq!(minhash(&set), minhash(&set));
    }
}
