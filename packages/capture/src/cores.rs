//! CPU placement for the pipeline threads.
//!
//! Phones mix fast and power-saving cores (Pixel 7a: 2 + 2 fast, 4 small).
//! Left to the scheduler, OCR threads often run on the small cores, several
//! times slower. [`performance_cores`] finds the fast ones from the cores'
//! maximum frequencies; [`pin_current_thread`] keeps a thread on them.

use std::path::Path;

/// The CPUs that are not in the slowest cluster: those whose maximum
/// frequency is above the lowest maximum frequency of all CPUs.
///
/// Empty when all cores are alike or the frequencies cannot be read (not
/// Linux/Android, or restricted): then threads are left to the scheduler.
#[must_use]
pub fn performance_cores() -> Vec<usize> {
    performance_cores_in(Path::new("/sys/devices/system/cpu"))
}

/// [`performance_cores`] for a sysfs CPU directory.
fn performance_cores_in(root: &Path) -> Vec<usize> {
    let mut frequencies: Vec<(usize, u64)> = Vec::new();
    for cpu in 0..1024 {
        let dir = root.join(format!("cpu{cpu}"));
        if !dir.exists() {
            break;
        }
        let Some(frequency) = std::fs::read_to_string(dir.join("cpufreq/cpuinfo_max_freq"))
            .ok()
            .and_then(|text| text.trim().parse::<u64>().ok())
        else {
            return Vec::new();
        };
        frequencies.push((cpu, frequency));
    }
    let Some(slowest) = frequencies.iter().map(|(_, frequency)| *frequency).min() else {
        return Vec::new();
    };
    frequencies
        .into_iter()
        .filter(|(_, frequency)| *frequency > slowest)
        .map(|(cpu, _)| cpu)
        .collect()
}

/// Restricts the calling thread to `cpus`. Returns whether it took effect
/// (never for an empty set, or off Linux/Android).
#[must_use]
pub fn pin_current_thread(cpus: &[usize]) -> bool {
    if cpus.is_empty() {
        return false;
    }
    pin(cpus)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn pin(cpus: &[usize]) -> bool {
    // SAFETY: `cpu_set_t` is plain data that CPU_ZERO initializes;
    // CPU_SET only writes inside it (indices beyond its size are skipped);
    // sched_setaffinity reads `size_of::<cpu_set_t>()` bytes of it for the
    // calling thread (pid 0).
    #[allow(unsafe_code)] // the affinity syscall has no safe wrapper in std
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        let capacity = 8 * std::mem::size_of::<libc::cpu_set_t>();
        for &cpu in cpus.iter().filter(|&&cpu| cpu < capacity) {
            libc::CPU_SET(cpu, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set) == 0
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
const fn pin(_cpus: &[usize]) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sysfs(frequencies: &[u64]) -> tempfile_dir::Dir {
        let dir = tempfile_dir::Dir::new();
        for (cpu, frequency) in frequencies.iter().enumerate() {
            let freq = dir.path().join(format!("cpu{cpu}/cpufreq"));
            std::fs::create_dir_all(&freq).unwrap();
            std::fs::write(freq.join("cpuinfo_max_freq"), format!("{frequency}\n")).unwrap();
        }
        dir
    }

    /// A scratch directory removed on drop (no extra dependency).
    mod tempfile_dir {
        pub struct Dir(std::path::PathBuf);

        impl Dir {
            pub fn new() -> Self {
                use std::sync::atomic::{AtomicUsize, Ordering};
                static NEXT: AtomicUsize = AtomicUsize::new(0);
                let path = std::env::temp_dir().join(format!(
                    "bocr-cores-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::SeqCst)
                ));
                std::fs::create_dir_all(&path).unwrap();
                Self(path)
            }

            pub fn path(&self) -> &std::path::Path {
                &self.0
            }
        }

        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    #[test]
    fn the_small_cores_are_left_out() {
        // Pixel 7a (Tensor G2): 4 x A55, 2 x A78, 2 x X1.
        let dir = sysfs(&[
            1_803_000, 1_803_000, 1_803_000, 1_803_000, 2_348_000, 2_348_000, 2_850_000, 2_850_000,
        ]);
        assert_eq!(performance_cores_in(dir.path()), [4, 5, 6, 7]);
    }

    #[test]
    fn alike_or_unknown_cores_are_not_pinned() {
        let alike = sysfs(&[2_000_000; 4]);
        assert_eq!(performance_cores_in(alike.path()), Vec::<usize>::new());
        let missing = tempfile_dir::Dir::new();
        assert_eq!(performance_cores_in(missing.path()), Vec::<usize>::new());
        assert!(!pin_current_thread(&[]));
    }
}
