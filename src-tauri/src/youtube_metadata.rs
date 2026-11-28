//! YouTube metadata generation.
//!
//! Titles, descriptions and tags are derived only from evidence Bread already
//! has about a clip: the source's own title and uploader, the ClipsAI segment
//! text, the stored transcript and the clip duration. Nothing is invented, so
//! the generator can never claim an event the clip does not contain.
//!
//! Generation is local and deterministic. `MetadataProvider` exists so a future
//! opt-in AI backend can be added, but Bread ships no cloud provider here and
//! never contacts one implicitly.

use serde::{Deserialize, Serialize};

/// Everything the generator may use. All fields come from Bread's database.
#[derive(Debug, Clone, Default)]
pub struct ClipEvidence {
    pub source_title: String,
    pub uploader: Option<String>,
    pub clip_title: String,
    pub segment_text: Option<String>,
    pub transcript_excerpt: Option<String>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClipMetadata {
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    pub category_id: String,
    pub generator: String,
}

pub trait MetadataProvider {
    fn name(&self) -> &'static str;
    fn generate(&self, evidence: &ClipEvidence) -> Result<ClipMetadata, String>;
}

/// YouTube's limits, enforced before anything is sent to Google.
pub const MAX_TITLE: usize = 100;
pub const MAX_DESCRIPTION: usize = 5000;
pub const MAX_TAG: usize = 30;
pub const MAX_TAGS_TOTAL: usize = 500;
/// A description with more than 15 hashtags is published with none of them, so
/// Bread never lets one grow past this.
pub const MAX_HASHTAGS: usize = 15;
/// The signal YouTube documents for Shorts, and the tag every Bread upload gets.
pub const SHORTS_HASHTAG: &str = "#Shorts";
/// Shorts stop at three minutes. Anything longer is published as a normal video.
pub const MAX_SHORTS_MS: u64 = 180_000;

const STOPWORDS: &[&str] = &[
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "but", "by", "can", "could", "did", "do", "does",
    "doing", "don", "down", "for", "from", "had", "has", "have", "he", "her", "here", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "like", "me", "more", "most", "my",
    "no", "not", "now", "of", "off", "on", "once", "one", "only", "or", "other", "our", "out",
    "over", "really", "said", "same", "she", "should", "so", "some", "still", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "thing", "things", "this",
    "those", "through", "to", "too", "under", "up", "us", "very", "was", "way", "we", "well",
    "were", "what", "when", "where", "which", "while", "who", "why", "will", "with", "would",
    "you", "your", "gonna", "wanna", "yeah", "okay", "ok", "uh", "um", "oh", "hey", "guys",
    "alright", "anyway", "actually", "basically", "literally", "stuff", "kind", "sort",
];

/// Categories that can be recognised from the clip's own words. Anything else
/// stays on YouTube's generic "People & Blogs" instead of guessing.
const CATEGORY_HINTS: &[(&str, &[&str])] = &[
    ("20", &["game", "games", "gaming", "gameplay", "ranked", "lobby", "valoran", "minecraft", "fortnite", "speedrun", "boss", "fps", "respawn"]),
    ("10", &["song", "songs", "music", "guitar", "album", "beat", "melody", "chorus", "singing", "producer"]),
    ("17", &["match", "goal", "league", "tournament", "coach", "season", "player", "score", "training", "sprint"]),
    ("27", &["tutorial", "lesson", "explain", "explained", "learn", "study", "course", "teacher", "homework"]),
    ("23", &["joke", "jokes", "funny", "laugh", "comedy", "prank"]),
    ("28", &["code", "coding", "programming", "software", "computer", "server", "model", "algorithm", "database"]),
    ("19", &["travel", "trip", "flight", "hotel", "city", "beach", "hike"]),
    ("26", &["recipe", "cooking", "style", "diy", "fitness", "workout"]),
];

fn clean_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut previous_space = false;
    for character in raw.chars() {
        let mapped = if character.is_control() { ' ' } else { character };
        if mapped.is_whitespace() {
            if !previous_space && !out.is_empty() {
                out.push(' ');
            }
            previous_space = true;
            continue;
        }
        previous_space = false;
        out.push(mapped);
    }
    out.trim().to_string()
}

fn strip_filler(sentence: &str) -> String {
    let mut current = sentence.trim().trim_matches(['"', '\'', '“', '”', '‘', '’']).trim().to_string();
    // Leading conjunctions and discourse markers carry no meaning in a title.
    loop {
        let lower = current.to_lowercase();
        let mut stripped = false;
        for filler in [
            "and then ", "and ", "but ", "so ", "then ", "like ", "well ", "you know, ", "i mean, ",
            "alright, ", "alright ", "okay, ", "okay ", "right, ", "anyway, ", "basically, ",
        ] {
            if lower.starts_with(filler) {
                current = current[filler.len()..].trim().to_string();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    current
}

fn sentences(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    for line in text.split(['\n', '\r']) {
        let mut current = String::new();
        let mut characters = line.chars().peekable();
        while let Some(character) = characters.next() {
            current.push(character);
            if matches!(character, '.' | '!' | '?') {
                // Keep decimals and abbreviations together: only end a sentence
                // when the next character is whitespace or the line ends.
                let next_is_break = characters.peek().is_none_or(|next| next.is_whitespace());
                if next_is_break {
                    let cleaned = clean_text(&current);
                    if !cleaned.is_empty() {
                        result.push(cleaned);
                    }
                    current.clear();
                }
            }
        }
        let cleaned = clean_text(&current);
        if !cleaned.is_empty() {
            result.push(cleaned);
        }
    }
    result
}

/// Cut to YouTube's limit on a word boundary, never mid-word.
pub fn clamp_title(raw: &str) -> String {
    let cleaned = clean_text(raw)
        .trim_matches(|character: char| matches!(character, '.' | ',' | ';' | ':' | '!' | '?' | '-' | '—' | '"' | '\'' | '“' | '”'))
        .trim()
        .to_string();
    if cleaned.chars().count() <= MAX_TITLE {
        return cleaned;
    }
    let mut out = String::new();
    for word in cleaned.split_whitespace() {
        let candidate = if out.is_empty() { word.to_string() } else { format!("{out} {word}") };
        if candidate.chars().count() > MAX_TITLE {
            break;
        }
        out = candidate;
    }
    if out.is_empty() {
        return cleaned.chars().take(MAX_TITLE).collect();
    }
    out.trim_matches(|character: char| matches!(character, ',' | ';' | ':' | '-' | '—')).to_string()
}

fn capitalise_first(value: &str) -> String {
    let mut characters = value.chars();
    match characters.next() {
        Some(first) => first.to_uppercase().collect::<String>() + characters.as_str(),
        None => String::new(),
    }
}

fn best_sentence(evidence: &ClipEvidence) -> Option<String> {
    let primary = evidence
        .segment_text
        .as_deref()
        .map(clean_text)
        .filter(|value| !value.is_empty())
        .or_else(|| evidence.transcript_excerpt.as_deref().map(clean_text).filter(|value| !value.is_empty()));
    let Some(text) = primary else { return None };
    let candidates: Vec<String> = sentences(&text)
        .into_iter()
        .map(|sentence| strip_filler(&sentence))
        .filter(|sentence| sentence.chars().any(|character| character.is_alphabetic()))
        .collect();
    if candidates.is_empty() {
        return None;
    }
    // A sentence that fits a title without being a two-word fragment reads best.
    let preferred = candidates
        .iter()
        .find(|sentence| {
            let length = sentence.chars().count();
            (18..=MAX_TITLE).contains(&length)
        })
        .cloned();
    Some(preferred.unwrap_or_else(|| {
        candidates
            .iter()
            .max_by_key(|sentence| sentence.chars().count().min(MAX_TITLE))
            .cloned()
            .unwrap_or_default()
    }))
}

fn fallback_title(evidence: &ClipEvidence) -> String {
    let clip = clean_text(&evidence.clip_title);
    let source = clean_text(&evidence.source_title);
    let candidates = [
        if clip.is_empty() || clip.eq_ignore_ascii_case("highlight") { String::new() } else { clip },
        if source.is_empty() { String::new() } else { format!("Clip from {source}") },
        if source.is_empty() { "Highlight".to_string() } else { source },
    ];
    for candidate in candidates {
        if !candidate.is_empty() {
            return clamp_title(&capitalise_first(&candidate));
        }
    }
    "Highlight".to_string()
}

fn tokens(text: &str) -> Vec<String> {
    text.split(|character: char| !(character.is_alphanumeric() || character == '\'' || character == '-'))
        .map(|word| word.trim_matches(['\'', '-']).to_lowercase())
        .filter(|word| word.chars().count() >= 3 && word.chars().count() <= MAX_TAG)
        .filter(|word| !STOPWORDS.contains(&word.as_str()))
        .filter(|word| word.chars().any(|character| character.is_alphabetic()))
        .collect()
}

fn tags_for(evidence: &ClipEvidence) -> Vec<String> {
    let body = evidence
        .segment_text
        .as_deref()
        .filter(|value| !value.trim().is_empty())
        .or(evidence.transcript_excerpt.as_deref())
        .unwrap_or_default();
    let corpus = format!("{} {} {}", body, evidence.clip_title, evidence.source_title);
    let mut counts: Vec<(String, usize, usize)> = Vec::new();
    for (position, token) in tokens(&corpus).into_iter().enumerate() {
        match counts.iter_mut().find(|(word, _, _)| word == &token) {
            Some(entry) => entry.1 += 1,
            None => counts.push((token, 1, position)),
        }
    }
    counts.sort_by(|left, right| right.1.cmp(&left.1).then(left.2.cmp(&right.2)));
    let mut tags: Vec<String> = Vec::new();
    let mut budget = 0usize;
    for (word, _, _) in counts {
        if tags.len() >= 8 {
            break;
        }
        if tags.contains(&word) {
            continue;
        }
        if budget + word.chars().count() + 1 > MAX_TAGS_TOTAL {
            break;
        }
        budget += word.chars().count() + 1;
        tags.push(word);
    }
    tags
}

fn category_for(evidence: &ClipEvidence) -> &'static str {
    let corpus = format!(
        "{} {} {}",
        evidence.source_title,
        evidence.clip_title,
        evidence.segment_text.as_deref().unwrap_or_default()
    )
    .to_lowercase();
    for (category, hints) in CATEGORY_HINTS {
        if hints.iter().any(|hint| corpus.contains(hint)) {
            return category;
        }
    }
    "22"
}

fn hashtag(word: &str) -> Option<String> {
    let cleaned: String = word
        .chars()
        .filter(|character| character.is_alphanumeric())
        .collect();
    if cleaned.chars().count() < 3 {
        return None;
    }
    let mut characters = cleaned.chars();
    let first = characters.next()?.to_uppercase().collect::<String>();
    Some(format!("#{first}{}", characters.as_str()))
}

/// Hashtags for the description: the Shorts signal first, then words the clip
/// actually contains. Nothing is invented here either — they come from the same
/// evidence as the tags.
pub fn hashtags_for(tags: &[String]) -> Vec<String> {
    let mut hashtags = vec![SHORTS_HASHTAG.to_string()];
    for tag in tags {
        if hashtags.len() >= 5 {
            break;
        }
        let Some(next) = hashtag(tag) else { continue };
        if next.eq_ignore_ascii_case(SHORTS_HASHTAG)
            || hashtags.iter().any(|existing| existing.eq_ignore_ascii_case(&next))
        {
            continue;
        }
        hashtags.push(next);
    }
    hashtags
}

fn count_hashtags(description: &str) -> usize {
    description
        .split_whitespace()
        .filter(|word| word.starts_with('#') && word.chars().count() > 1)
        .count()
}

/// Guarantee the Shorts hashtag on an upload, including on a description the
/// user edited. Nothing is added when the line would push the description past
/// YouTube's 15-hashtag limit, because a 16th hashtag makes Google ignore every
/// hashtag on the video.
pub fn ensure_shorts_hashtags(description: &str, tags: &[String]) -> String {
    let trimmed = description.trim_end().to_string();
    if trimmed.to_lowercase().contains("#shorts") {
        return trimmed;
    }
    let existing = count_hashtags(&trimmed);
    if existing >= MAX_HASHTAGS {
        return trimmed;
    }
    // Hashtags already in the text are never printed twice, in either case.
    let present: Vec<String> = trimmed
        .split_whitespace()
        .filter(|word| word.starts_with('#') && word.chars().count() > 1)
        .map(|word| word.trim_start_matches('#').to_lowercase())
        .collect();
    let mut additions: Vec<String> = Vec::new();
    for hashtag in hashtags_for(tags) {
        if existing + additions.len() >= MAX_HASHTAGS {
            break;
        }
        let bare = hashtag.trim_start_matches('#').to_lowercase();
        if present.contains(&bare)
            || additions.iter().any(|added| added.trim_start_matches('#').eq_ignore_ascii_case(&bare))
        {
            continue;
        }
        additions.push(hashtag);
    }
    if additions.is_empty() {
        return trimmed;
    }
    // A description that already ends in a hashtag line keeps one line: the new
    // hashtags join it instead of starting a second paragraph of duplicates.
    let (body, tail) = match trimmed.rfind('\n') {
        Some(index) => (&trimmed[..index], Some(&trimmed[index + 1..])),
        None => (trimmed.as_str(), None),
    };
    let tail_is_hashtags = tail
        .map(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            !words.is_empty() && words.iter().all(|word| word.starts_with('#') && word.chars().count() > 1)
        })
        .unwrap_or(false);
    let candidate = if tail_is_hashtags {
        let merged = format!("{} {}", tail.unwrap_or_default(), additions.join(" "));
        if body.is_empty() { merged } else { format!("{body}\n{merged}") }
    } else if trimmed.is_empty() {
        additions.join(" ")
    } else {
        format!("{trimmed}\n\n{}", additions.join(" "))
    };
    if candidate.chars().count() > MAX_DESCRIPTION {
        return trimmed;
    }
    candidate
}

fn description_for(evidence: &ClipEvidence, summary: &str, tags: &[String]) -> String {
    let mut lines: Vec<String> = Vec::new();
    let spoken = capitalise_first(summary.trim().trim_end_matches(['.', '!', '?']));
    if !spoken.is_empty() {
        lines.push(format!("{spoken}."));
    }
    let source = clean_text(&evidence.source_title);
    if !source.is_empty() {
        let credit = match evidence.uploader.as_deref().map(clean_text) {
            Some(uploader) if !uploader.is_empty() => format!("Clip from “{source}” by {uploader}."),
            _ => format!("Clip from “{source}”."),
        };
        lines.push(credit);
    }
    let hashtags = hashtags_for(tags);
    if !hashtags.is_empty() {
        lines.push(hashtags.join(" "));
    }
    let mut description = lines.join("\n\n");
    if description.chars().count() > MAX_DESCRIPTION {
        description = description.chars().take(MAX_DESCRIPTION).collect();
    }
    description
}

pub struct LocalMetadataProvider;

impl MetadataProvider for LocalMetadataProvider {
    fn name(&self) -> &'static str {
        "local"
    }

    fn generate(&self, evidence: &ClipEvidence) -> Result<ClipMetadata, String> {
        let summary = best_sentence(evidence);
        let title = match summary.as_deref() {
            Some(sentence) => clamp_title(&capitalise_first(sentence)),
            None => fallback_title(evidence),
        };
        let title = if title.is_empty() { "Highlight".to_string() } else { title };
        let tags = tags_for(evidence);
        let description = description_for(evidence, summary.as_deref().unwrap_or(""), &tags);
        Ok(ClipMetadata {
            title,
            description,
            tags,
            category_id: category_for(evidence).to_string(),
            generator: self.name().to_string(),
        })
    }
}

pub fn generate(evidence: &ClipEvidence) -> ClipMetadata {
    LocalMetadataProvider
        .generate(evidence)
        .unwrap_or_else(|_| ClipMetadata {
            title: fallback_title(evidence),
            description: String::new(),
            tags: Vec::new(),
            category_id: "22".to_string(),
            generator: "local".to_string(),
        })
}

/// Two clips from the same recording must not ship identical titles. Duplicates
/// are disambiguated with an honest ordinal, never with invented content.
pub fn make_titles_distinct(items: &mut [ClipMetadata]) {
    let mut used: Vec<String> = Vec::new();
    for item in items.iter_mut() {
        if !used.iter().any(|existing| existing.eq_ignore_ascii_case(&item.title)) {
            used.push(item.title.clone());
            continue;
        }
        let base = item.title.clone();
        let mut ordinal = 2;
        loop {
            let candidate = clamp_title(&format!("{base} (part {ordinal})"));
            if !used.iter().any(|existing| existing.eq_ignore_ascii_case(&candidate)) {
                used.push(candidate.clone());
                item.title = candidate;
                break;
            }
            ordinal += 1;
            if ordinal > 50 {
                break;
            }
        }
    }
}

/// Validate what the user typed before it can reach Google.
pub fn validate_metadata(title: &str, description: &str, tags: &[String]) -> Result<(), String> {
    let title = title.trim();
    if title.is_empty() {
        return Err("A YouTube title cannot be empty.".into());
    }
    if title.chars().count() > MAX_TITLE {
        return Err(format!("YouTube titles are limited to {MAX_TITLE} characters."));
    }
    if title.chars().any(char::is_control) {
        return Err("Titles cannot contain line breaks or control characters.".into());
    }
    // Descriptions are multi-paragraph by design: line breaks are content, not
    // control characters. Everything else in that category still stays out.
    if description
        .chars()
        .any(|character| character.is_control() && !matches!(character, '\n' | '\r' | '\t'))
    {
        return Err("Descriptions cannot contain control characters.".into());
    }
    if title.contains('<') || title.contains('>') {
        return Err("YouTube does not accept < or > in a title.".into());
    }
    if description.chars().count() > MAX_DESCRIPTION {
        return Err(format!("YouTube descriptions are limited to {MAX_DESCRIPTION} characters."));
    }
    if description.contains('<') || description.contains('>') {
        return Err("YouTube does not accept < or > in a description.".into());
    }
    let hashtags = count_hashtags(description);
    if hashtags > MAX_HASHTAGS {
        return Err(format!(
            "YouTube ignores every hashtag when a description has more than {MAX_HASHTAGS}. This one has {hashtags}; remove {} before uploading.",
            hashtags - MAX_HASHTAGS
        ));
    }
    let mut budget = 0usize;
    for tag in tags {
        let trimmed = tag.trim();
        if trimmed.is_empty() {
            return Err("Remove the empty tag or give it a name.".into());
        }
        if trimmed.chars().count() > MAX_TAG {
            return Err(format!("Each tag is limited to {MAX_TAG} characters: “{trimmed}”."));
        }
        if trimmed.contains('<') || trimmed.contains('>') || trimmed.contains(',') {
            return Err("Tags cannot contain commas, < or >.".into());
        }
        budget += trimmed.chars().count() + 1;
    }
    if budget > MAX_TAGS_TOTAL {
        return Err("YouTube allows about 500 characters of tags in total.".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evidence() -> ClipEvidence {
        ClipEvidence {
            source_title: "Late night stream: ranked climb".into(),
            uploader: Some("Bread Demo".into()),
            clip_title: "Ranked comeback".into(),
            segment_text: Some(
                "I did not expect that to happen. The whole lobby rotated onto the point and we held it for ninety seconds."
                    .into(),
            ),
            transcript_excerpt: Some("That was the strangest fight of the night.".into()),
            duration_ms: 42_000,
        }
    }

    #[test]
    fn title_is_drawn_from_the_clip_sentence_and_fits_youtube() {
        let metadata = generate(&evidence());
        assert!(metadata.title.len() <= 100, "title was {} chars", metadata.title.len());
        assert!(!metadata.title.is_empty());
        assert!(metadata.title.contains("expect"), "unexpected title: {}", metadata.title);
        assert!(!metadata.title.contains('.'), "trailing sentence punctuation kept: {}", metadata.title);
    }

    #[test]
    fn description_starts_as_a_sentence() {
        let metadata = generate(&evidence());
        let first = metadata.description.chars().next().unwrap_or_default();
        assert!(first.is_uppercase(), "description started with {first:?}: {}", metadata.description);
    }

    #[test]
    fn description_does_not_invent_attribution() {
        let mut without_credit = evidence();
        without_credit.uploader = None;
        without_credit.source_title = String::new();
        let metadata = generate(&without_credit);
        assert!(!metadata.description.to_lowercase().contains("by "));
        assert!(!metadata.description.contains("Bread Demo"));
    }

    #[test]
    fn tags_only_use_words_from_the_evidence() {
        let metadata = generate(&evidence());
        let allowed: String = format!(
            "{} {} {}",
            evidence().segment_text.unwrap_or_default(),
            evidence().source_title,
            evidence().clip_title
        )
        .to_lowercase();
        for tag in &metadata.tags {
            assert!(allowed.contains(&tag.to_lowercase()), "tag not in evidence: {tag}");
        }
        assert!(!metadata.tags.is_empty());
    }

    #[test]
    fn missing_transcript_still_produces_usable_metadata() {
        let mut empty = evidence();
        empty.segment_text = None;
        empty.transcript_excerpt = None;
        let metadata = generate(&empty);
        assert!(!metadata.title.is_empty());
        assert!(metadata.title.len() <= 100);
        assert!(!metadata.description.is_empty());
    }

    #[test]
    fn long_sentences_are_cut_without_splitting_a_word() {
        let mut long = evidence();
        long.segment_text = Some("word ".repeat(120));
        let metadata = generate(&long);
        assert!(metadata.title.len() <= 100);
        assert!(!metadata.title.ends_with("wor"));
    }

    #[test]
    fn titles_in_one_batch_are_distinct() {
        let first = generate(&evidence());
        let mut second = evidence();
        second.segment_text = Some("Nobody expected the final push to work at all.".into());
        let second = generate(&second);
        assert_ne!(first.title, second.title);
    }

    #[test]
    fn category_follows_evidence() {
        let mut gaming = evidence();
        gaming.source_title = "Valorant ranked highlights".into();
        gaming.segment_text = Some("That was the best round of the game.".into());
        assert_eq!(generate(&gaming).category_id, "20");

        let mut unknown = evidence();
        unknown.source_title = "Sunday afternoon".into();
        unknown.clip_title = "That moment".into();
        unknown.segment_text = Some("We talked about the week for a while.".into());
        assert_eq!(generate(&unknown).category_id, "22");
    }

    #[test]
    fn descriptions_carry_the_shorts_hashtag_and_words_from_the_clip() {
        let metadata = generate(&evidence());
        assert!(
            metadata.description.contains(SHORTS_HASHTAG),
            "no Shorts hashtag: {}",
            metadata.description
        );
        let hashtags: Vec<&str> = metadata
            .description
            .split_whitespace()
            .filter(|word| word.starts_with('#'))
            .collect();
        assert!(hashtags.len() >= 2, "only {hashtags:?} in {}", metadata.description);
        assert!(hashtags.len() <= MAX_HASHTAGS);
        let generated = metadata.description.to_lowercase();
        let allowed = format!(
            "{} {} {}",
            evidence().segment_text.unwrap_or_default(),
            evidence().source_title,
            evidence().clip_title
        )
        .to_lowercase();
        for hashtag in hashtags.iter().skip(1) {
            let bare = hashtag.trim_start_matches('#').to_lowercase();
            assert!(allowed.contains(&bare), "invented hashtag: {hashtag} in {generated}");
        }
    }

    #[test]
    fn the_shorts_hashtag_is_restored_without_breaking_the_hashtag_limit() {
        let restored = ensure_shorts_hashtags("My own words.", &["ranked".into()]);
        assert!(restored.starts_with("My own words."));
        assert!(restored.contains(SHORTS_HASHTAG));
        assert!(restored.contains("#Ranked"));

        // Already there: untouched, never duplicated.
        let existing = "Already #Shorts here.";
        assert_eq!(ensure_shorts_hashtags(existing, &["ranked".into()]), existing);

        // Fifteen hashtags: adding a sixteenth would make YouTube drop them all.
        let full: Vec<String> = (1..=MAX_HASHTAGS).map(|index| format!("#tag{index}")).collect();
        let full = full.join(" ");
        assert_eq!(ensure_shorts_hashtags(&full, &["ranked".into()]), full);

        // A description that already ends in a hashtag line keeps one line, with
        // no duplicated tags in a different case.
        let merged = ensure_shorts_hashtags("A clip.\n\n#build #thats #right", &["build".into(), "thats".into(), "right".into(), "sense".into()]);
        assert_eq!(merged, "A clip.\n\n#build #thats #right #Shorts #Sense");
        assert_eq!(merged.matches('#').count(), 5);

        let too_many: Vec<String> = (1..=MAX_HASHTAGS + 1).map(|index| format!("#t{index}")).collect();
        assert!(validate_metadata("Title", &too_many.join(" "), &[]).is_err());
    }

    #[test]
    fn description_and_tags_respect_youtube_limits() {
        let metadata = generate(&evidence());
        assert!(metadata.description.len() <= 5000);
        let total: usize = metadata.tags.iter().map(|tag| tag.len() + 1).sum();
        assert!(total <= 500, "tags used {total} characters");
        assert!(metadata.tags.iter().all(|tag| tag.len() <= 30));
    }

    #[test]
    fn duplicate_titles_are_disambiguated_without_changing_the_first() {
        let mut items = vec![generate(&evidence()), generate(&evidence())];
        let first = items[0].title.clone();
        make_titles_distinct(&mut items);
        assert_eq!(items[0].title, first);
        assert_ne!(items[0].title, items[1].title);
        assert!(items[1].title.chars().count() <= MAX_TITLE);
    }

    #[test]
    fn descriptions_keep_their_paragraph_breaks() {
        let metadata = generate(&evidence());
        assert!(metadata.description.contains('\n'), "no paragraph break: {}", metadata.description);
        assert!(
            validate_metadata(&metadata.title, &metadata.description, &metadata.tags).is_ok(),
            "generated metadata was refused: {}",
            validate_metadata(&metadata.title, &metadata.description, &metadata.tags).unwrap_err()
        );
        assert!(validate_metadata("Title", "First line.\n\nSecond line.", &[]).is_ok());
        assert!(validate_metadata("Title\nbreak", "Body", &[]).is_err());
        assert!(validate_metadata("Title", "Bad\u{0007}bell", &[]).is_err());
    }

    #[test]
    fn user_edits_are_validated_before_upload() {
        assert!(validate_metadata("A real title", "Body", &["tag".into()]).is_ok());
        assert!(validate_metadata("   ", "Body", &[]).is_err());
        assert!(validate_metadata(&"x".repeat(101), "Body", &[]).is_err());
        assert!(validate_metadata("Title", "Body", &["x".repeat(31)]).is_err());
        assert!(validate_metadata("Title <b>", "Body", &[]).is_err());
        assert!(validate_metadata("Title", "Body", &["a,b".into()]).is_err());
    }
}
