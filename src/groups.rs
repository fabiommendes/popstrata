//! The groups of the sampled individuals, such as sampling locations.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

#[derive(Clone, Debug, Default)]
pub struct Groups {
    /// Labels in alphabetical order.
    pub labels: Vec<String>,
    /// Group of each individual, for those that have one.
    pub members: Vec<Option<usize>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    individual: String,
    group: Option<String>,
}

impl Groups {
    /// Puts all individuals outside any group.
    pub fn none(individuals: usize) -> Self {
        Self { labels: Vec::new(), members: vec![None; individuals] }
    }

    pub fn new(of_individual: &[Option<&str>]) -> Self {
        let mut labels: Vec<String> =
            of_individual.iter().flatten().map(|&label| label.to_owned()).collect();
        labels.sort();
        labels.dedup();
        let position = |label: &str| labels.iter().position(|other| other == label);
        let members = of_individual.iter().map(|label| label.and_then(position)).collect();
        Self { labels, members }
    }

    /// Reads a table with the columns `individual` and `group`.
    ///
    /// Individuals with an empty group, or that are not in the table, belong
    /// to no group.
    pub fn read(path: &Path, individuals: &[String]) -> Result<Self> {
        let read = || -> Result<HashMap<String, Option<String>>> {
            let delimiter = if path.extension().is_some_and(|e| e == "tsv") { b'\t' } else { b',' };
            let mut reader = csv::ReaderBuilder::new().delimiter(delimiter).from_path(path)?;
            let mut groups = HashMap::new();
            for row in reader.deserialize() {
                let row: Row = row?;
                ensure!(
                    individuals.contains(&row.individual),
                    "individual {:?} is not in the genotypes",
                    row.individual
                );
                let old = groups.insert(row.individual.clone(), row.group);
                ensure!(old.is_none(), "individual {:?} is repeated", row.individual);
            }
            Ok(groups)
        };
        let groups =
            read().with_context(|| format!("cannot read the groups from {}", path.display()))?;
        let of_individual: Vec<Option<&str>> =
            individuals.iter().map(|id| groups.get(id).and_then(|g| g.as_deref())).collect();
        Ok(Self::new(&of_individual))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_are_sorted_and_empty_groups_are_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("groups.csv");
        std::fs::write(&path, "individual,group\nb,north\na,\nc,east\n").unwrap();
        let ids = ["a", "b", "c", "d"].map(str::to_owned);
        let groups = Groups::read(&path, &ids).unwrap();
        assert_eq!(groups.labels, ["east", "north"]);
        assert_eq!(groups.members, [None, Some(1), Some(0), None]);
    }

    #[test]
    fn unknown_individuals_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("groups.csv");
        std::fs::write(&path, "individual,group\nzz,north\n").unwrap();
        assert!(Groups::read(&path, &["a".to_owned()]).is_err());
    }
}
