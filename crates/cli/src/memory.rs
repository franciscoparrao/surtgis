//! Memory estimation and streaming decision logic.

use anyhow::{Result, anyhow};
use std::path::Path;

/// Parse a memory size string into bytes.
/// Supports units: B, KB/K, MB/M, GB/G, TB/T, KIB, MIB, GIB, TIB
/// Examples: "4G", "1024MB", "500MiB", "2.5GB"
pub fn parse_memory_size(s: &str) -> Result<u64> {
    let s = s.trim();
    if s.is_empty() {
        return Err(anyhow!("Invalid memory size format: empty string"));
    }

    // Extract numeric part and unit
    let (num_str, unit) = {
        let mut i = 0;
        let bytes = s.as_bytes();
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
            i += 1;
        }
        if i == 0 {
            return Err(anyhow!(
                "Invalid memory size format: no number found in '{}'",
                s
            ));
        }
        (&s[..i], s[i..].trim().to_lowercase())
    };

    let num: f64 = num_str
        .parse()
        .map_err(|_| anyhow!("Invalid number in memory size: {}", num_str))?;

    if num < 0.0 {
        return Err(anyhow!("Memory size must be positive: {}", s));
    }

    let multiplier = match unit.as_str() {
        "" | "b" => 1u64,
        "kb" | "k" => 1_000u64,
        "mb" | "m" => 1_000_000u64,
        "gb" | "g" => 1_000_000_000u64,
        "tb" | "t" => 1_000_000_000_000u64,
        "kib" => 1024u64,
        "mib" => 1024u64 * 1024u64,
        "gib" => 1024u64 * 1024u64 * 1024u64,
        "tib" => 1024u64 * 1024u64 * 1024u64 * 1024u64,
        _ => return Err(anyhow!("Unknown unit in memory size: {}", unit)),
    };

    let result = (num * multiplier as f64).round() as u64;
    Ok(result)
}

/// Estimate the decompressed size of a GeoTIFF file.
/// Reads metadata (width, height) without decompressing data.
/// Assumes Float64 (8 bytes per pixel).
pub fn estimate_decompressed_size(path: &Path) -> Result<u64> {
    use surtgis_core::io::strip_reader::StripReader;

    let reader =
        StripReader::open(path).map_err(|e| anyhow!("Failed to read TIFF metadata: {}", e))?;

    let total_pixels = reader.rows() as u64 * reader.cols() as u64;
    let bytes_per_pixel = 8u64; // Float64

    Ok(total_pixels * bytes_per_pixel)
}

/// Working memory of the in-memory path of a focal-window terrain command,
/// in bytes per cell: the Float64 input and output rasters (8 + 8) plus the
/// Float32 conversion on write and allocator slack. Measured 22.5 B/cell
/// for `terrain slope` on a 10,000 x 10,000 DEM (2.25 GB peak RSS).
pub const IN_MEMORY_BYTES_PER_CELL: u64 = 24;

/// Share of the available memory the in-memory path may plan to use when
/// no `--max-memory` is given; the rest is headroom for the OS, the page
/// cache and other processes.
pub const AVAILABLE_FRACTION: f64 = 0.7;

/// Budget used when the available memory cannot be read (non-Linux hosts):
/// small enough for an 8 GB laptop.
pub const FALLBACK_BUDGET_BYTES: u64 = 4_000_000_000;

/// Memory this process may still use, in bytes, or `None` when it cannot be
/// read.
///
/// On Linux it is the smaller of `MemAvailable` (`/proc/meminfo`) and the
/// room left under the process's cgroup v2 limit (`memory.max` minus
/// `memory.current`). The cgroup term matters under systemd-run, Docker or
/// Slurm, where the limit is far below the host's free RAM and exceeding it
/// gets the process killed.
pub fn available_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let host = meminfo.lines().find_map(|l| {
            let kb = l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?;
            kb.trim().parse::<u64>().ok().map(|k| k * 1024)
        })?;
        Some(match cgroup_room_bytes() {
            Some(room) => host.min(room),
            None => host,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Room left under this process's cgroup v2 memory limit, if it has one.
#[cfg(target_os = "linux")]
fn cgroup_room_bytes() -> Option<u64> {
    let cg = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    // cgroup v2: a single line "0::/path".
    let rel = cg.lines().find_map(|l| l.strip_prefix("0::"))?.trim();
    let dir = Path::new("/sys/fs/cgroup").join(rel.trim_start_matches('/'));
    let max = std::fs::read_to_string(dir.join("memory.max")).ok()?;
    let max: u64 = max.trim().parse().ok()?; // "max" (no limit) fails to parse
    let current: u64 = std::fs::read_to_string(dir.join("memory.current"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    Some(max.saturating_sub(current))
}

/// Outcome of [`stream_decision`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamDecision {
    /// Use the bounded-memory streaming path.
    pub stream: bool,
    /// Estimated working memory of the in-memory path, in bytes.
    pub needed: u64,
    /// Memory budget it was compared against, in bytes.
    pub budget: u64,
}

/// Pure decision rule behind [`should_stream`].
///
/// Streams only when the in-memory path would need more than the budget:
/// `--max-memory` when given, otherwise [`AVAILABLE_FRACTION`] of the
/// available memory, otherwise [`FALLBACK_BUDGET_BYTES`].
pub fn stream_decision(
    cells: u64,
    max_memory_bytes: Option<u64>,
    available_bytes: Option<u64>,
) -> StreamDecision {
    let needed = cells.saturating_mul(IN_MEMORY_BYTES_PER_CELL);
    let budget = match (max_memory_bytes, available_bytes) {
        (Some(limit), _) => limit,
        (None, Some(avail)) => (avail as f64 * AVAILABLE_FRACTION) as u64,
        (None, None) => FALLBACK_BUDGET_BYTES,
    };
    StreamDecision {
        stream: needed > budget,
        needed,
        budget,
    }
}

/// Decide whether a focal-window terrain command uses the streaming path.
///
/// `--streaming` forces it. Otherwise the in-memory path is used whenever
/// its estimated working memory fits the budget (see [`stream_decision`]),
/// because it is the faster path. Until v1.10.4 any file larger than 500 MB
/// was streamed regardless of the RAM available, and `--max-memory` could
/// not raise that limit.
///
/// Prints a note when it switches to streaming on its own.
pub fn should_stream(
    file_path: &Path,
    max_memory_bytes: Option<u64>,
    force_streaming: bool,
) -> Result<bool> {
    if force_streaming {
        return Ok(true);
    }
    // An unreadable input (missing, not a TIFF) is not decided here: the
    // in-memory reader reports it with its classified error and exit code
    // (e.g. 3 for not found), which this wrapper's message would lose.
    let Ok(bytes) = estimate_decompressed_size(file_path) else {
        return Ok(false);
    };
    let cells = bytes / 8;
    let d = stream_decision(cells, max_memory_bytes, available_memory_bytes());
    if d.stream {
        let source = if max_memory_bytes.is_some() {
            "the --max-memory limit"
        } else {
            "the memory budget (70% of the available RAM)"
        };
        eprintln!(
            "Note: the in-memory path needs ~{} MB, more than {} ({} MB); \
             switching to streaming mode.",
            d.needed / 1_000_000,
            source,
            d.budget / 1_000_000
        );
    }
    Ok(d.stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_memory_size_bytes() {
        assert_eq!(parse_memory_size("100").unwrap(), 100);
        assert_eq!(parse_memory_size("100b").unwrap(), 100);
        assert_eq!(parse_memory_size("100B").unwrap(), 100);
    }

    #[test]
    fn test_parse_memory_size_decimal() {
        assert_eq!(parse_memory_size("1.5KB").unwrap(), 1500);
        assert_eq!(parse_memory_size("2.5MB").unwrap(), 2_500_000);
    }

    #[test]
    fn test_parse_memory_size_case_insensitive() {
        assert_eq!(parse_memory_size("1kb").unwrap(), 1000);
        assert_eq!(parse_memory_size("1KB").unwrap(), 1000);
        assert_eq!(parse_memory_size("1Kb").unwrap(), 1000);
    }

    #[test]
    fn test_parse_memory_size_decimal_units() {
        assert_eq!(parse_memory_size("1MB").unwrap(), 1_000_000);
        assert_eq!(parse_memory_size("2GB").unwrap(), 2_000_000_000);
        assert_eq!(parse_memory_size("1TB").unwrap(), 1_000_000_000_000);
    }

    #[test]
    fn test_parse_memory_size_binary_units() {
        assert_eq!(parse_memory_size("1KiB").unwrap(), 1024);
        assert_eq!(parse_memory_size("1MiB").unwrap(), 1024 * 1024);
        assert_eq!(parse_memory_size("1GiB").unwrap(), 1024 * 1024 * 1024);
        assert_eq!(
            parse_memory_size("1TiB").unwrap(),
            1024 * 1024 * 1024 * 1024
        );
    }

    #[test]
    fn test_parse_memory_size_with_whitespace() {
        assert_eq!(parse_memory_size("  100  ").unwrap(), 100);
        assert_eq!(parse_memory_size("1 MB").unwrap(), 1_000_000);
        assert_eq!(parse_memory_size("  2  GB  ").unwrap(), 2_000_000_000);
    }

    #[test]
    fn test_parse_memory_size_errors() {
        assert!(parse_memory_size("").is_err());
        assert!(parse_memory_size("MB").is_err());
        assert!(parse_memory_size("-100MB").is_err());
        assert!(parse_memory_size("100XB").is_err());
    }

    const GB: u64 = 1_000_000_000;

    #[test]
    fn large_file_stays_in_memory_when_ram_allows() {
        // 20,000 x 20,000 = 1.6 GB Float32 file, ~9.6 GB working set: the
        // pre-1.10.5 rule streamed it (file > 500 MB) even with 22 GB free.
        let d = stream_decision(400_000_000, None, Some(22 * GB));
        assert!(!d.stream, "{d:?}");
        assert_eq!(d.needed, 9_600_000_000);
    }

    #[test]
    fn streams_when_available_ram_is_short() {
        let d = stream_decision(400_000_000, None, Some(8 * GB));
        assert!(d.stream, "{d:?}");
        assert_eq!(d.budget, 5_600_000_000);
    }

    #[test]
    fn max_memory_overrides_available_ram_both_ways() {
        // Raising: 16 GB allows the 9.6 GB working set even on a small host.
        assert!(!stream_decision(400_000_000, Some(16 * GB), Some(4 * GB)).stream);
        // Lowering: 2 GB forces streaming even on a large host.
        assert!(stream_decision(400_000_000, Some(2 * GB), Some(64 * GB)).stream);
    }

    #[test]
    fn unknown_available_ram_uses_fallback_budget() {
        // 10,000 x 10,000: 2.4 GB fits the 4 GB fallback; 20K does not.
        assert!(!stream_decision(100_000_000, None, None).stream);
        assert!(stream_decision(400_000_000, None, None).stream);
    }

    #[test]
    fn huge_cell_counts_do_not_overflow() {
        let d = stream_decision(u64::MAX, None, Some(64 * GB));
        assert!(d.stream);
        assert_eq!(d.needed, u64::MAX);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn available_memory_is_readable_on_linux() {
        let avail = available_memory_bytes().expect("MemAvailable must be readable");
        assert!(avail > 0);
    }
}
