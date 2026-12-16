//! The settings of a run, as written in the configuration file.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub data: Data,
    pub model: Model,
    #[serde(default)]
    pub admixture: Admixture,
    #[serde(default)]
    pub frequencies: Frequencies,
    #[serde(default)]
    pub origin: Origin,
    #[serde(default)]
    pub hint: Hint,
    #[serde(default)]
    pub run: Run,
    #[serde(default)]
    pub output: Output,
}

/// Input files. Relative paths start at the folder of the configuration file.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Data {
    /// A `.bed` file or a `.csv`/`.tsv` table.
    pub genotypes: PathBuf,
    /// A table with the columns `individual` and `group`.
    pub groups: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// Number of populations to infer.
    pub populations: usize,
    #[serde(default)]
    pub ancestry: Ancestry,
    #[serde(default)]
    pub frequencies: FrequencyModel,
    #[serde(default)]
    pub groups: GroupRole,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Ancestry {
    /// Each individual has a share of its genome from each population.
    #[default]
    Admixed,
    /// Each individual comes from a single population.
    Single,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum FrequencyModel {
    /// All populations drifted from the same ancestral population.
    #[default]
    Correlated,
    /// The frequencies of a population say nothing about the other ones.
    Independent,
}

/// What the groups of the individuals say about their ancestry.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GroupRole {
    #[default]
    Ignored,
    /// Each group is a population. Its members come from there, except for a
    /// few that are migrants or have a migrant ancestor.
    Origin,
    /// Members of a group tend to have similar ancestries. The data says how
    /// similar they are.
    Hint,
}

/// Prior of the ancestry of admixed individuals.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Admixture {
    /// Shape of the Dirichlet prior. Small values mean little admixture. It is
    /// the starting value if it is estimated.
    pub concentration: f64,
    pub estimate: bool,
    /// The estimated concentration has a uniform prior from zero to this value.
    pub max_concentration: f64,
}

impl Default for Admixture {
    fn default() -> Self {
        Self { concentration: 1.0, estimate: true, max_concentration: 10.0 }
    }
}

/// Prior of the allele frequencies.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Frequencies {
    /// Shape of the Dirichlet prior of the frequencies, or of the ancestral
    /// frequencies in the correlated model.
    pub allele_prior: f64,
    /// Mean of the gamma prior of the drift of each population.
    pub drift_mean: f64,
    /// Standard deviation of the gamma prior of the drift.
    pub drift_sd: f64,
    pub learn_from: LearnFrom,
}

impl Default for Frequencies {
    fn default() -> Self {
        Self {
            allele_prior: 1.0,
            drift_mean: 0.05,
            drift_sd: 0.05,
            learn_from: LearnFrom::Everyone,
        }
    }
}

/// The individuals that the allele frequencies are estimated from.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LearnFrom {
    #[default]
    Everyone,
    /// Only those that have a group.
    Grouped,
}

/// Settings of the groups that are the origin of their members.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Origin {
    /// Prior probability that a member is a migrant or descends from one.
    pub migration_rate: f64,
    /// How many generations back a migrant ancestor is looked for. Zero looks
    /// only for individuals that are migrants themselves.
    pub generations: u32,
}

impl Default for Origin {
    fn default() -> Self {
        Self { migration_rate: 0.05, generations: 2 }
    }
}

/// Settings of the groups that are a hint of the ancestry of their members.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Hint {
    /// Starting value of the similarity among groups. Groups are all alike
    /// when it is large, and then they tell nothing about the ancestry.
    pub similarity: f64,
    /// The similarity has a uniform prior from zero to this value.
    pub max_similarity: f64,
}

impl Default for Hint {
    fn default() -> Self {
        Self { similarity: 1.0, max_similarity: 20.0 }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Run {
    /// Iterations that are discarded at the start.
    pub burn_in: u64,
    /// Iterations after the burn-in.
    pub iterations: u64,
    /// Without a seed, each run is different.
    pub seed: Option<u64>,
    /// Number of threads. Zero uses all processors.
    pub threads: usize,
}

impl Run {
    /// Number of iterations, with the burn-in.
    pub fn total(&self) -> u64 {
        self.burn_in + self.iterations
    }
}

impl Default for Run {
    fn default() -> Self {
        Self { burn_in: 10_000, iterations: 20_000, seed: None, threads: 0 }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Output {
    pub directory: PathBuf,
    /// Probability inside the credible intervals of the ancestries.
    pub interval: f64,
    /// Number of iterations between two lines of the trace.
    pub trace_every: u64,
}

impl Default for Output {
    fn default() -> Self {
        Self { directory: "results".into(), interval: 0.9, trace_every: 10 }
    }
}

impl Config {
    /// Reads a configuration file and resolves the paths that it has.
    pub fn read(path: &Path) -> Result<Self> {
        let read = || -> Result<Self> { Ok(toml::from_str(&fs::read_to_string(path)?)?) };
        let mut config =
            read().with_context(|| format!("cannot read the settings from {}", path.display()))?;
        let folder = path.parent().unwrap_or(Path::new(""));
        config.data.genotypes = folder.join(&config.data.genotypes);
        config.data.groups = config.data.groups.map(|groups| folder.join(groups));
        config.output.directory = folder.join(&config.output.directory);
        Ok(config)
    }

    /// Checks the rules that the types do not express.
    pub fn validate(&self) -> Result<()> {
        let Self { model, admixture, frequencies, origin, hint, run, output, .. } = self;
        let positive = |value: f64| value > 0.0 && value.is_finite();
        ensure!(
            (1..=usize::from(u8::MAX)).contains(&model.populations),
            "model.populations must be from 1 to 255"
        );
        ensure!(positive(admixture.concentration), "admixture.concentration must be positive");
        ensure!(
            !admixture.estimate
                || (admixture.concentration < admixture.max_concentration
                    && admixture.max_concentration.is_finite()),
            "admixture.concentration must be less than admixture.max_concentration"
        );
        ensure!(positive(frequencies.allele_prior), "frequencies.allele_prior must be positive");
        ensure!(
            positive(frequencies.drift_mean) && frequencies.drift_mean < 1.0,
            "frequencies.drift_mean must be between 0 and 1"
        );
        ensure!(positive(frequencies.drift_sd), "frequencies.drift_sd must be positive");
        ensure!(
            (0.0..=1.0).contains(&origin.migration_rate),
            "origin.migration_rate must be from 0 to 1"
        );
        ensure!(origin.generations <= 20, "origin.generations must be 20 or less");
        ensure!(
            positive(hint.similarity)
                && hint.similarity < hint.max_similarity
                && hint.max_similarity.is_finite(),
            "hint.similarity must be between 0 and hint.max_similarity"
        );
        ensure!(run.iterations > 0, "run.iterations must be positive");
        ensure!(
            output.interval > 0.0 && output.interval < 1.0,
            "output.interval must be between 0 and 1"
        );
        ensure!(output.trace_every > 0, "output.trace_every must be positive");
        let needs_groups =
            model.groups != GroupRole::Ignored || frequencies.learn_from == LearnFrom::Grouped;
        ensure!(
            !needs_groups || self.data.groups.is_some(),
            "these settings need the groups of the individuals in data.groups"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = "[data]\ngenotypes = 'a.bed'\n[model]\npopulations = 3\n";

    #[test]
    fn only_the_data_and_the_number_of_populations_are_required() {
        let config: Config = toml::from_str(MINIMAL).unwrap();
        config.validate().unwrap();
        assert_eq!(config.model.ancestry, Ancestry::Admixed);
        assert_eq!(config.model.frequencies, FrequencyModel::Correlated);
    }

    #[test]
    fn unknown_settings_are_rejected() {
        assert!(toml::from_str::<Config>(&format!("{MINIMAL}K = 3\n")).is_err());
    }

    #[test]
    fn roles_need_a_group_file() {
        let config: Config = toml::from_str(&format!("{MINIMAL}groups = 'hint'\n")).unwrap();
        assert!(config.validate().is_err());
    }

    #[test]
    fn paths_start_at_the_folder_of_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run.toml");
        fs::write(&path, MINIMAL).unwrap();
        let config = Config::read(&path).unwrap();
        assert_eq!(config.data.genotypes, dir.path().join("a.bed"));
        assert_eq!(config.output.directory, dir.path().join("results"));
    }
}
