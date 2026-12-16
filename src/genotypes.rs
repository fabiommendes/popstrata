//! The genotype matrix and the files it is read from.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

/// Code of an allele copy that was not observed.
pub const MISSING: u8 = u8::MAX;

#[derive(Clone, Debug, PartialEq)]
pub struct Locus {
    pub name: String,
    pub alleles: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Genotypes {
    pub individuals: Vec<String>,
    pub loci: Vec<Locus>,
    /// Number of allele copies of each individual at each locus.
    pub ploidy: usize,
    /// Allele codes by individual, copy and locus.
    codes: Vec<u8>,
    /// Position of the first allele of each locus in a list of all alleles.
    offsets: Vec<u32>,
}

impl Genotypes {
    /// Creates the matrix, and drops the alleles that nobody carries.
    ///
    /// The codes are by individual, locus and copy.
    pub fn new(
        individuals: Vec<String>,
        mut loci: Vec<Locus>,
        ploidy: usize,
        mut codes: Vec<u8>,
    ) -> Result<Self> {
        ensure!(!individuals.is_empty(), "there are no individuals");
        ensure!(!loci.is_empty(), "there are no loci");
        ensure!(
            codes.len() == individuals.len() * loci.len() * ploidy,
            "the number of allele copies does not match the individuals and loci"
        );
        drop_unused_alleles(&mut loci, &mut codes, ploidy);
        let offsets = loci
            .iter()
            .scan(0_u32, |next, locus| {
                let offset = *next;
                *next += locus.alleles.len() as u32;
                Some(offset)
            })
            .collect();
        // The sampler reads one copy of the genome at a time.
        let codes = codes
            .chunks_exact(loci.len() * ploidy)
            .flat_map(|row| (0..ploidy).flat_map(|copy| row[copy..].iter().step_by(ploidy)))
            .copied()
            .collect();
        Ok(Self { individuals, loci, ploidy, codes, offsets })
    }

    /// Reads a PLINK `.bed` file or a `.csv`/`.tsv` table.
    pub fn read(path: &Path) -> Result<Self> {
        let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        match extension {
            "bed" => read_bed(path),
            "csv" => read_table(path, b','),
            "tsv" => read_table(path, b'\t'),
            _ => bail!("unknown genotype format: use .bed, .csv or .tsv"),
        }
        .with_context(|| format!("cannot read the genotypes from {}", path.display()))
    }

    /// Allele codes of one copy of the genome of an individual.
    pub fn copy(&self, individual: usize, copy: usize) -> &[u8] {
        let loci = self.loci.len();
        &self.codes[(individual * self.ploidy + copy) * loci..][..loci]
    }

    /// Iterates over the observed alleles of an individual, as positions in
    /// the list of all alleles.
    pub fn alleles(&self, individual: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.ploidy).flat_map(move |copy| {
            let codes = self.copy(individual, copy).iter().zip(&self.offsets);
            let observed = codes.filter(|&(&code, _)| code != MISSING);
            observed.map(|(&code, &offset)| offset as usize + usize::from(code))
        })
    }

    /// Position of the first allele of each locus in a list of all alleles.
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// Number of alleles of all loci together.
    pub fn num_alleles(&self) -> usize {
        self.loci.iter().map(|locus| locus.alleles.len()).sum()
    }

    /// Number of copies of each allele in the whole sample.
    pub fn allele_counts(&self) -> Vec<u32> {
        let mut counts = vec![0; self.num_alleles()];
        for individual in 0..self.individuals.len() {
            self.alleles(individual).for_each(|allele| counts[allele] += 1);
        }
        counts
    }
}

fn drop_unused_alleles(loci: &mut [Locus], codes: &mut [u8], ploidy: usize) {
    let width = loci.len() * ploidy;
    let mut used: Vec<Vec<bool>> = loci.iter().map(|l| vec![false; l.alleles.len()]).collect();
    for row in codes.chunks_exact(width) {
        for (copies, used) in row.chunks_exact(ploidy).zip(&mut used) {
            for &code in copies.iter().filter(|&&code| code != MISSING) {
                used[usize::from(code)] = true;
            }
        }
    }
    let new_codes: Vec<Vec<u8>> = used
        .iter()
        .map(|used| {
            let mut next = 0;
            let renumber = |&used: &bool| {
                let code = next;
                next += u8::from(used);
                code
            };
            used.iter().map(renumber).collect()
        })
        .collect();
    for (locus, used) in loci.iter_mut().zip(&used) {
        let mut used = used.iter();
        locus.alleles.retain(|_| *used.next().expect("one flag per allele"));
    }
    for row in codes.chunks_exact_mut(width) {
        for (copies, new_codes) in row.chunks_exact_mut(ploidy).zip(&new_codes) {
            for code in copies.iter_mut().filter(|code| **code != MISSING) {
                *code = new_codes[usize::from(*code)];
            }
        }
    }
}

//
// Tables
//

/// Reads a table with one individual per line and one locus per column.
///
/// A cell has the alleles separated by `/`. An empty cell or an allele written
/// as `.` is missing.
fn read_table(path: &Path, delimiter: u8) -> Result<Genotypes> {
    let mut reader = csv::ReaderBuilder::new().delimiter(delimiter).from_path(path)?;
    let header = reader.headers()?.clone();
    ensure!(header.get(0) == Some("individual"), "the first column must be \"individual\"");
    let mut loci: Vec<Locus> = header
        .iter()
        .skip(1)
        .map(|name| Locus { name: name.to_owned(), alleles: Vec::new() })
        .collect();
    let mut seen: Vec<HashMap<String, u8>> = vec![HashMap::new(); loci.len()];
    let mut individuals = Vec::new();
    let mut rows: Vec<Vec<Vec<u8>>> = Vec::new();

    for record in reader.records() {
        let record = record?;
        let individual = record[0].to_owned();
        let mut row = Vec::with_capacity(loci.len());
        for ((cell, locus), seen) in record.iter().skip(1).zip(&mut loci).zip(&mut seen) {
            let mut copies = Vec::new();
            for allele in cell.split('/').map(str::trim).filter(|_| !cell.trim().is_empty()) {
                copies.push(match allele {
                    "" | "." => MISSING,
                    _ => code_of(allele, locus, seen)?,
                });
            }
            row.push(copies);
        }
        individuals.push(individual);
        rows.push(row);
    }

    let ploidy = rows.iter().flatten().map(Vec::len).max().unwrap_or(0);
    ensure!(ploidy > 0, "all genotypes are missing");
    let mut codes = Vec::with_capacity(rows.len() * loci.len() * ploidy);
    for (row, individual) in rows.iter().zip(&individuals) {
        for (copies, locus) in row.iter().zip(&loci) {
            match copies.len() {
                0 => codes.extend(std::iter::repeat_n(MISSING, ploidy)),
                n if n == ploidy => codes.extend(copies),
                n => bail!(
                    "individual {individual:?} has {n} alleles at locus {:?}, \
                     but other genotypes have {ploidy}",
                    locus.name
                ),
            }
        }
    }
    Genotypes::new(individuals, loci, ploidy, codes)
}

fn code_of(allele: &str, locus: &mut Locus, seen: &mut HashMap<String, u8>) -> Result<u8> {
    if let Some(&code) = seen.get(allele) {
        return Ok(code);
    }
    let code = u8::try_from(locus.alleles.len()).ok().filter(|&code| code != MISSING);
    let code = code.with_context(|| format!("locus {:?} has too many alleles", locus.name))?;
    locus.alleles.push(allele.to_owned());
    seen.insert(allele.to_owned(), code);
    Ok(code)
}

//
// PLINK
//

const BED_HEADER: [u8; 3] = [0x6c, 0x1b, 0x01];

/// Reads a `.bed` file, with the `.bim` and `.fam` files next to it.
fn read_bed(path: &Path) -> Result<Genotypes> {
    let bytes = fs::read(path)?;
    let bim = read_text(&path.with_extension("bim"))?;
    let fam = read_text(&path.with_extension("fam"))?;

    let individuals: Vec<String> = columns(&fam)
        .map(|row| row.get(1).map(|id| (*id).to_owned()).context("a .fam line is too short"))
        .collect::<Result<_>>()?;
    let loci: Vec<Locus> = columns(&bim)
        .map(|row| {
            ensure!(row.len() >= 6, "a .bim line has less than 6 columns");
            let alleles = vec![row[4].to_owned(), row[5].to_owned()];
            Ok(Locus { name: row[1].to_owned(), alleles })
        })
        .collect::<Result<_>>()?;

    let block = individuals.len().div_ceil(4);
    ensure!(bytes.starts_with(&BED_HEADER), "it is not a .bed file in the variant-major layout");
    ensure!(
        bytes.len() == BED_HEADER.len() + block * loci.len(),
        "the .bed file size does not match the .bim and .fam files"
    );

    let mut codes = vec![MISSING; individuals.len() * loci.len() * 2];
    for (locus, block) in bytes[BED_HEADER.len()..].chunks_exact(block).enumerate() {
        for individual in 0..individuals.len() {
            let genotype = match (block[individual / 4] >> (2 * (individual % 4))) & 0b11 {
                0b00 => [0, 0],
                0b10 => [0, 1],
                0b11 => [1, 1],
                _ => [MISSING, MISSING],
            };
            let start = (individual * loci.len() + locus) * 2;
            codes[start..start + 2].copy_from_slice(&genotype);
        }
    }
    Genotypes::new(individuals, loci, 2, codes)
}

fn read_text(path: &Path) -> Result<String> {
    fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))
}

fn columns(text: &str) -> impl Iterator<Item = Vec<&str>> {
    text.lines().map(|line| line.split_whitespace().collect::<Vec<_>>()).filter(|r| !r.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_str(content: &str) -> Result<Genotypes> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("data.csv");
        fs::write(&path, content)?;
        Genotypes::read(&path)
    }

    #[test]
    fn tables_keep_the_order_of_first_appearance() {
        let data = read_str("individual,a,b\nx,C/T,120/124\ny,T/T,\nz,./C,122/120\n").unwrap();
        assert_eq!(data.individuals, ["x", "y", "z"]);
        assert_eq!(data.loci[1].alleles, ["120", "124", "122"]);
        assert_eq!(data.codes[0..][..4], [0, 0, 1, 1]);
        assert_eq!(data.codes[4..][..4], [1, MISSING, 1, MISSING]);
        assert_eq!(data.codes[8..][..4], [MISSING, 2, 0, 0]);
        assert_eq!(data.offsets(), [0, 2]);
        assert_eq!(data.allele_counts(), [2, 3, 2, 1, 1]);
    }

    #[test]
    fn tables_with_mixed_ploidy_are_rejected() {
        let error = read_str("individual,a\nx,C/T\ny,T\n").unwrap_err();
        assert!(format!("{error:#}").contains("has 1 alleles"));
    }

    #[test]
    fn bed_files_are_decoded_and_lose_unused_alleles() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bed");
        fs::write(path.with_extension("bim"), "1 r1 0 1 A G\n1 r2 0 2 C T\n").unwrap();
        fs::write(path.with_extension("fam"), "f a 0 0 0 -9\nf b 0 0 0 -9\nf c 0 0 0 -9\n")
            .unwrap();
        // r1: AA, AG, missing. r2: TT for everybody.
        fs::write(&path, [0x6c, 0x1b, 0x01, 0b01_10_00, 0b11_11_11]).unwrap();
        let data = Genotypes::read(&path).unwrap();
        assert_eq!(data.codes[0..][..4], [0, 0, 0, 0]);
        assert_eq!(data.codes[4..][..4], [0, 0, 1, 0]);
        assert_eq!(data.codes[8..][..4], [MISSING, 0, MISSING, 0]);
        assert_eq!(data.loci[1].alleles, ["T"]);
    }
}
