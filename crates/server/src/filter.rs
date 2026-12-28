use crate::store::{self, Track};
use anyhow::Result;
use common::{
    db::raw_embeddings,
    env,
    vector::{raw_distance, similarity},
};
use diesel::sqlite::SqliteConnection;
use std::collections::HashMap;

const SAME_AUDIO: f32 = 0.011;

#[derive(Clone, Copy)]
pub struct Filter {
    versions: Option<(Match, Level)>,
    min_duration: Option<i32>,
    max_duration: Option<i32>,
    min_duration_decrease: Option<f64>,
    max_duration_increase: Option<f64>,
    min_similarity: f32,
}

#[derive(Clone, Copy)]
pub struct Durations {
    min: i32,
    max: i32,
}

impl Durations {
    pub const ANY: Self = Self {
        min: 0,
        max: i32::MAX,
    };

    pub fn allow(self, duration: i32) -> bool {
        duration <= 0 || (self.min..=self.max).contains(&duration)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Match {
    Title,
    TitleAndArtist,
}

#[derive(Clone, Copy)]
enum Level {
    Recording,
    Song,
}

impl Level {
    fn max_distance(self) -> f32 {
        match self {
            Self::Recording => 0.1,
            Self::Song => 0.3,
        }
    }
}

// Count whole seconds of allowed change before adding or subtracting them.
// Parsing the percentage, dividing by 100 and multiplying by the duration
// can leave an exact whole second up to two floats below its true value.
fn allowed_change(seconds: i32, fraction: f64) -> i32 {
    (f64::from(seconds) * fraction).next_up().next_up() as i32
}

impl Filter {
    pub fn from_env() -> Result<Self, env::Error> {
        let min_duration = seconds("MIN_DURATION")?;
        let max_duration = seconds("MAX_DURATION")?;
        if let (Some(min), Some(max)) = (min_duration, max_duration)
            && min > max
        {
            let reason = format!("must not be shorter than MIN_DURATION ({min}s)");
            let value = env::var("MAX_DURATION").unwrap_or_default();
            return Err(env::invalid("MAX_DURATION", value, reason));
        }
        Ok(Self {
            versions: versions()?,
            min_duration,
            max_duration,
            min_duration_decrease: percentage("MIN_DURATION_DECREASE", 100.0)?,
            max_duration_increase: percentage("MAX_DURATION_INCREASE", f64::INFINITY)?,
            min_similarity: min_similarity()?,
        })
    }

    pub fn durations(&self, seeds: impl IntoIterator<Item = i32>) -> Durations {
        let known: Vec<i32> = seeds.into_iter().filter(|&d| d > 0).collect();
        let mut durations = Durations {
            min: self.min_duration.unwrap_or(Durations::ANY.min),
            max: self.max_duration.unwrap_or(Durations::ANY.max),
        };
        if let (Some(&shortest), Some(decrease)) = (known.iter().min(), self.min_duration_decrease)
        {
            let min = shortest - allowed_change(shortest, decrease);
            durations.min = durations.min.max(min);
        }
        if let (Some(&longest), Some(increase)) = (known.iter().max(), self.max_duration_increase) {
            let max = longest.saturating_add(allowed_change(longest, increase));
            durations.max = durations.max.min(max);
        }
        durations
    }

    pub fn apply(
        &self,
        conn: &mut SqliteConnection,
        seeds: &[i32],
        candidates: &[i32],
        limit: usize,
    ) -> Result<Vec<(i32, Track)>> {
        let all: Vec<i32> = seeds.iter().chain(candidates).copied().collect();
        let mut tracks = store::tracks_by_idx(conn, &all)?;
        let durations = self.durations(
            seeds
                .iter()
                .filter_map(|i| tracks.get(i))
                .map(|t| t.duration),
        );
        let duplicates = Duplicates::load(conn, &all, &tracks, self.versions)?;

        let mut taken: Vec<i32> = seeds
            .iter()
            .copied()
            .filter(|i| tracks.contains_key(i))
            .collect();
        let mut kept = Vec::new();
        for &i in candidates {
            if kept.len() == limit {
                break;
            }
            let Some(track) = tracks.get(&i) else {
                continue;
            };
            if !durations.allow(track.duration) || taken.iter().any(|&j| duplicates.are(i, j)) {
                continue;
            }
            taken.push(i);
            kept.push(i);
        }
        Ok(kept
            .into_iter()
            .filter_map(|i| Some((i, tracks.remove(&i)?)))
            .collect())
    }

    pub fn neighbors(
        &self,
        conn: &mut SqliteConnection,
        id: &str,
        n: usize,
    ) -> Result<Option<Vec<(f32, Track)>>> {
        let Some((seed, list)) = store::neighbors(conn, id)? else {
            return Ok(None);
        };

        let distances: HashMap<i32, f32> = list.0.iter().map(|n| (n.idx, n.distance)).collect();
        let ids: Vec<i32> = list
            .0
            .iter()
            .take_while(|n| similarity(n.distance) >= self.min_similarity)
            .map(|n| n.idx)
            .collect();
        let mut considered = (2 * n).min(ids.len());

        let kept = loop {
            let kept = self.apply(conn, &[seed], &ids[..considered], n)?;
            if kept.len() == n || considered == ids.len() {
                break kept;
            }
            considered = ids.len();
        };

        Ok(Some(
            kept.into_iter()
                .map(|(i, track)| (distances[&i], track))
                .collect(),
        ))
    }
}

struct Duplicates {
    near_identical_pairs: HashMap<(i32, i32), f32>,
    versions: Option<Versions>,
}

impl Duplicates {
    fn load(
        conn: &mut SqliteConnection,
        idx: &[i32],
        tracks: &HashMap<i32, Track>,
        versions: Option<(Match, Level)>,
    ) -> Result<Self> {
        Ok(Self {
            near_identical_pairs: store::near_identical_pairs(conn, idx)?,
            versions: match versions {
                Some((matching, level)) => Some(Versions::load(conn, tracks, matching, level)?),
                None => None,
            },
        })
    }

    fn are(&self, i: i32, j: i32) -> bool {
        let same_audio = self
            .near_identical_pairs
            .get(&(i.min(j), i.max(j)))
            .is_some_and(|&distance| distance < SAME_AUDIO);
        same_audio || self.versions.as_ref().is_some_and(|v| v.are(i, j))
    }
}

struct Versions {
    matching: Match,
    max_distance: f32,
    titles: HashMap<i32, String>,
    embeddings: HashMap<i32, Vec<f32>>,
    artist_ids: HashMap<i32, Vec<String>>,
    artist_names: HashMap<i32, String>,
}

impl Versions {
    fn load(
        conn: &mut SqliteConnection,
        tracks: &HashMap<i32, Track>,
        matching: Match,
        level: Level,
    ) -> Result<Self> {
        let titles: HashMap<i32, String> = tracks
            .iter()
            .map(|(&i, t)| (i, title_key(&t.title)))
            .collect();
        let shared = with_shared_title(&titles);
        let (artist_ids, artist_names) = match matching {
            Match::TitleAndArtist => (
                store::artist_ids(conn, &shared)?,
                shared
                    .iter()
                    .map(|&i| (i, tracks[&i].artist.trim().to_lowercase()))
                    .collect(),
            ),
            Match::Title => (HashMap::new(), HashMap::new()),
        };
        Ok(Self {
            matching,
            max_distance: level.max_distance(),
            embeddings: raw_embeddings(conn, &shared)?,
            artist_ids,
            artist_names,
            titles,
        })
    }

    fn are(&self, i: i32, j: i32) -> bool {
        self.titles[&i] == self.titles[&j]
            && (self.matching == Match::Title || self.share_artist(i, j))
            && self.sound_alike(i, j)
    }

    fn share_artist(&self, i: i32, j: i32) -> bool {
        if let (Some(a), Some(b)) = (self.artist_ids.get(&i), self.artist_ids.get(&j)) {
            return a.iter().any(|id| b.contains(id));
        }
        let (a, b) = (&self.artist_names[&i], &self.artist_names[&j]);
        !a.is_empty() && a == b
    }

    fn sound_alike(&self, i: i32, j: i32) -> bool {
        self.embeddings
            .get(&i)
            .zip(self.embeddings.get(&j))
            .is_some_and(|(a, b)| raw_distance(a, b) < self.max_distance)
    }
}

fn versions() -> Result<Option<(Match, Level)>, env::Error> {
    let strategy = env::var_or("DEDUP_STRATEGY", "title+artist");
    let matching = match strategy.trim().to_lowercase().as_str() {
        "title+artist" => Match::TitleAndArtist,
        "title" => Match::Title,
        "off" => return Ok(None),
        _ => {
            let reason = "expected title+artist, title or off";
            return Err(env::invalid("DEDUP_STRATEGY", strategy, reason));
        }
    };
    let level = env::var_or("DEDUP_LEVEL", "recording");
    let level = match level.trim().to_lowercase().as_str() {
        "recording" => Level::Recording,
        "song" => Level::Song,
        _ => {
            return Err(env::invalid(
                "DEDUP_LEVEL",
                level,
                "expected recording or song",
            ));
        }
    };
    Ok(Some((matching, level)))
}

fn seconds(name: &'static str) -> Result<Option<i32>, env::Error> {
    let Some(value) = env::var(name) else {
        return Ok(None);
    };
    let lower = value.trim().to_lowercase();
    let (number, scale) = [("h", 3600.0), ("m", 60.0), ("s", 1.0)]
        .into_iter()
        .find_map(|(unit, scale)| Some((lower.strip_suffix(unit)?, scale)))
        .unwrap_or((&lower, 1.0));
    match number.trim().parse::<f64>() {
        Ok(n) if n.is_finite() && n >= 0.0 => Ok(Some((n * scale).round() as i32)),
        _ => Err(env::invalid(
            name,
            value,
            "expected a duration in seconds, e.g. 90, 90s, 5m or 1h",
        )),
    }
}

fn min_similarity() -> Result<f32, env::Error> {
    Ok(percentage("MIN_SIMILARITY", 100.0)?.unwrap_or(0.0) as f32)
}

fn percentage(name: &'static str, max: f64) -> Result<Option<f64>, env::Error> {
    let Some(value) = env::var(name) else {
        return Ok(None);
    };
    match value.trim().trim_end_matches('%').trim().parse::<f64>() {
        Ok(percent) if percent.is_finite() && (0.0..=max).contains(&percent) => {
            Ok(Some(percent / 100.0))
        }
        _ if max.is_finite() => Err(env::invalid(
            name,
            value,
            format!("expected a percentage from 0 to {max}, e.g. 50 or 50%"),
        )),
        _ => Err(env::invalid(
            name,
            value,
            "expected a percentage, e.g. 50 or 50%",
        )),
    }
}

fn with_shared_title(titles: &HashMap<i32, String>) -> Vec<i32> {
    let mut count: HashMap<&str, usize> = HashMap::new();
    for title in titles.values() {
        *count.entry(title).or_default() += 1;
    }
    titles
        .iter()
        .filter(|(_, title)| count[title.as_str()] > 1)
        .map(|(&i, _)| i)
        .collect()
}

fn title_key(title: &str) -> String {
    let lower = title.to_lowercase();
    let (mut plain, mut depth) = (String::new(), 0u32);
    for c in lower.chars() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            _ if depth == 0 => plain.push(c),
            _ => {}
        }
    }
    let mut cut = plain.as_str();
    for sep in [" - ", " – ", " — ", " feat. ", " ft. ", " featuring "] {
        if let Some(at) = cut.find(sep) {
            cut = &cut[..at];
        }
    }
    let mut key = words(cut);
    if key.is_empty() {
        key = words(&lower);
    }
    if key.is_empty() {
        key = lower.trim().to_string();
    }
    let parts = part_numbers(&lower);
    if parts.is_empty() {
        key
    } else {
        format!("{key} #{}", parts.join(" "))
    }
}

fn part_numbers(lower: &str) -> Vec<&str> {
    const MARKERS: [&str; 10] = [
        "part", "pt", "vol", "volume", "op", "chapter", "movement", "mvt", "act", "book",
    ];
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let mut numbers: Vec<&str> = words
        .windows(2)
        .filter(|w| MARKERS.contains(&w[0]) && is_numeral(w[1]))
        .map(|w| w[1])
        .collect();
    for sep in [" - ", " – ", " — "] {
        if let Some((_, after)) = lower.split_once(sep)
            && let Some((first, _)) = after.split_once(". ")
            && is_numeral(first)
        {
            numbers.push(first);
        }
    }
    numbers
}

fn is_numeral(word: &str) -> bool {
    const WORDS: [&str; 10] = [
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    ];
    !word.is_empty()
        && (word.chars().all(|c| c.is_ascii_digit())
            || word.chars().all(|c| "ivxlc".contains(c))
            || WORDS.contains(&word))
}

fn words(s: &str) -> String {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::Filter;

    fn filter(decrease: f64, increase: f64) -> Filter {
        Filter {
            versions: None,
            min_duration: None,
            max_duration: None,
            min_duration_decrease: Some(decrease),
            max_duration_increase: Some(increase),
            min_similarity: 0.0,
        }
    }

    #[test]
    fn duration_limits_include_exact_percentage_boundaries() {
        let bounds = filter(0.70, 0.15).durations([100]);
        assert!(bounds.allow(30));
        assert!(bounds.allow(115));
        assert!(!bounds.allow(29));
        assert!(!bounds.allow(116));

        let bounds = filter(0.29, 0.57).durations([100]);
        assert!(bounds.allow(71));
        assert!(bounds.allow(157));
    }

    #[test]
    fn decimal_percentages_include_exact_whole_seconds() {
        let bounds = filter(32.16 / 100.0, 64.32 / 100.0).durations([3125]);
        assert!(bounds.allow(2120));
        assert!(bounds.allow(5135));
        assert!(!bounds.allow(2119));
        assert!(!bounds.allow(5136));
    }

    #[test]
    fn fractional_seconds_do_not_expand_duration_limits() {
        let bounds = filter(0.25, 0.25).durations([101, 203]);
        assert!(!bounds.allow(75));
        assert!(bounds.allow(76));
        assert!(bounds.allow(253));
        assert!(!bounds.allow(254));
    }

    #[test]
    fn large_increases_saturate_at_the_longest_duration() {
        let bounds = filter(0.0, 1.0).durations([i32::MAX]);
        assert!(bounds.allow(i32::MAX));
    }
}
