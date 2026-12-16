//! Runs the program on small files.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

/// Writes two groups of six individuals that share no allele, and one
/// individual without a group that looks like the second one.
fn write_data(folder: &Path, settings: &str) {
    let mut genotypes = "individual,a,b,c,d,e,f,g,h\n".to_owned();
    let mut groups = "individual,group\n".to_owned();
    for i in 0..13 {
        let cell = if i < 6 { ",A/A" } else { ",G/G" };
        genotypes += &format!("i{i}{}\n", cell.repeat(8));
        groups += &format!("i{i},{}\n", ["west", "east", ""][i / 6]);
    }
    fs::write(folder.join("genotypes.csv"), genotypes).unwrap();
    fs::write(folder.join("groups.csv"), groups).unwrap();
    let config = format!(
        "[data]\ngenotypes = 'genotypes.csv'\ngroups = 'groups.csv'\n\
         [run]\nburn_in = 500\niterations = 1000\nseed = 5\n{settings}"
    );
    fs::write(folder.join("run.toml"), config).unwrap();
}

fn run(folder: &Path, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_popstrata"))
        .arg(folder.join("run.toml"))
        .args(options)
        .output()
        .unwrap()
}

fn rows(path: &Path) -> Vec<Vec<String>> {
    let mut reader = csv::Reader::from_path(path).unwrap();
    reader.records().map(|row| row.unwrap().iter().map(str::to_owned).collect()).collect()
}

#[test]
fn it_classifies_individuals_with_a_reference_panel() {
    let folder = tempfile::tempdir().unwrap();
    write_data(
        folder.path(),
        "[model]\npopulations = 2\nancestry = 'single'\ngroups = 'origin'\n\
         [origin]\nmigration_rate = 0.0\n[frequencies]\nlearn_from = 'grouped'\n",
    );
    let output = run(folder.path(), &["--quiet"]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

    let ancestry = fs::read_to_string(folder.path().join("results/ancestry.csv")).unwrap();
    assert!(ancestry.starts_with("individual,group,east,west\n"));
    let ancestry = rows(&folder.path().join("results/ancestry.csv"));
    assert_eq!(ancestry[12][..2], ["i12", ""]);
    assert!(ancestry[12][2].parse::<f64>().unwrap() > 0.99);
    let origins = rows(&folder.path().join("results/origins.csv"));
    assert_eq!(origins.len(), 12 * 2);
    assert_eq!(origins[0], ["i0", "west", "", "", "1.00000"]);
}

#[test]
fn the_number_of_threads_does_not_change_the_results() {
    let folder = tempfile::tempdir().unwrap();
    write_data(folder.path(), "[model]\npopulations = 3\ngroups = 'hint'\n");
    let results = ["1", "5"].map(|threads| {
        let directory = folder.path().join(threads);
        let options = ["--threads", threads, "-o", directory.to_str().unwrap()];
        assert!(run(folder.path(), &options).status.success());
        ["ancestry.csv", "frequencies.csv", "trace.csv"]
            .map(|name| fs::read_to_string(directory.join(name)).unwrap())
    });
    assert!(results[0] == results[1]);
}

#[test]
fn the_summary_can_repeat_the_run() {
    let folder = tempfile::tempdir().unwrap();
    write_data(folder.path(), "[model]\npopulations = 2\n");
    assert!(run(folder.path(), &["--seed", "9", "-k", "1"]).status.success());
    let summary = fs::read_to_string(folder.path().join("results/summary.toml")).unwrap();
    let summary: toml::Table = summary.parse().unwrap();
    assert_eq!(summary["seed"].as_integer(), Some(9));
    assert_eq!(summary["settings"]["model"]["populations"].as_integer(), Some(1));
    assert!(summary["ln_evidence"].as_float().unwrap().is_finite());
}

#[test]
fn errors_say_which_setting_is_wrong() {
    let folder = tempfile::tempdir().unwrap();
    write_data(folder.path(), "[model]\npopulations = 1\ngroups = 'origin'\n");
    let output = run(folder.path(), &[]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("there are 2 groups"));
}
