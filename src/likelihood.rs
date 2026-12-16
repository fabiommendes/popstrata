//! Reads the frequencies of the alleles of an individual in batches.

use rayon::prelude::*;

use crate::batch::{BATCH, Batch};
use crate::genotypes::{Genotypes, MISSING};

/// The alleles of one copy of the genome of an individual, in the loci of a
/// batch.
#[derive(Debug)]
pub struct Alleles {
    /// Bit masks: all ones if the allele is the first one, if it is another
    /// one, and if it is missing.
    masks: [[u32; BATCH]; 3],
    /// Positions in the list of all alleles. It is zero if the allele is
    /// missing.
    pub cells: [u32; BATCH],
    /// One for observed alleles and zero for the missing ones.
    pub observed: [u32; BATCH],
}

impl Default for Alleles {
    fn default() -> Self {
        Self { masks: [[0; BATCH]; 3], cells: [0; BATCH], observed: [0; BATCH] }
    }
}

impl Alleles {
    /// Reads the alleles. The end of a partial batch is missing data.
    #[inline(always)]
    pub fn read(&mut self, genotypes: &Genotypes, individual: usize, copy: usize, batch: usize) {
        let range = batch * BATCH..((batch + 1) * BATCH).min(genotypes.loci.len());
        let mut codes = [MISSING; BATCH];
        let mut offsets = [0; BATCH];
        codes[..range.len()].copy_from_slice(&genotypes.copy(individual, copy)[range.clone()]);
        offsets[..range.len()].copy_from_slice(&genotypes.offsets()[range]);
        for i in 0..BATCH {
            let observed = u32::from(codes[i] != MISSING);
            self.observed[i] = observed;
            self.cells[i] = (offsets[i] + u32::from(codes[i])) * observed;
        }
        let [first, other, missing] = &mut self.masks;
        for i in 0..BATCH {
            first[i] = u32::from(codes[i] != 0).wrapping_sub(1);
            missing[i] = u32::from(codes[i] != MISSING).wrapping_sub(1);
            other[i] = !(first[i] | missing[i]);
        }
    }
}

/// A value for each allele and population, such as its frequency.
///
/// It is a copy of a table with one row for each allele, in a layout that is
/// faster to read.
#[derive(Debug)]
pub struct AlleleTable {
    populations: usize,
    layout: Layout,
}

#[derive(Debug)]
enum Layout {
    /// No locus has more than two alleles. There is an item for each batch and
    /// population, with the values of both alleles.
    Biallelic(Vec<[Batch; 2]>),
    /// The original table.
    Rows(Vec<f32>),
}

impl AlleleTable {
    pub fn new(genotypes: &Genotypes, populations: usize) -> Self {
        let is_biallelic = genotypes.loci.iter().all(|locus| locus.alleles.len() <= 2);
        let batches = genotypes.loci.len().div_ceil(BATCH);
        Self {
            populations,
            layout: if is_biallelic {
                Layout::Biallelic(vec![[[0.0; BATCH]; 2]; batches * populations])
            } else {
                Layout::Rows(vec![0.0; genotypes.num_alleles() * populations])
            },
        }
    }

    /// Copies a table with a row for each allele and a column for each
    /// population.
    pub fn update(&mut self, genotypes: &Genotypes, values: &[f64]) {
        let populations = self.populations;
        match &mut self.layout {
            Layout::Rows(rows) => {
                let rows = rows.par_iter_mut().with_min_len(4096);
                rows.zip(values).for_each(|(out, &x)| *out = x as f32);
            }
            Layout::Biallelic(batches) => {
                let loci = genotypes.loci.par_chunks(BATCH);
                let offsets = genotypes.offsets().par_chunks(BATCH);
                let batches = batches.par_chunks_exact_mut(populations);
                batches.zip(loci).zip(offsets).with_min_len(16).for_each(
                    |((batch, loci), offsets)| {
                        for (i, (locus, &offset)) in loci.iter().zip(offsets).enumerate() {
                            for allele in 0..locus.alleles.len() {
                                let row = (offset as usize + allele) * populations;
                                let values = &values[row..][..populations];
                                batch
                                    .iter_mut()
                                    .zip(values)
                                    .for_each(|(out, &x)| out[allele][i] = x as f32);
                            }
                        }
                    },
                );
            }
        }
    }

    /// Finds the values of some alleles in each population. A missing allele
    /// has the value `missing`.
    #[inline(always)]
    pub fn read(&self, batch: usize, alleles: &Alleles, missing: f32, out: &mut [Batch]) {
        match &self.layout {
            Layout::Biallelic(batches) => {
                let values = &batches[batch * self.populations..][..self.populations];
                let [is_first, is_second, is_missing] = &alleles.masks;
                let missing = missing.to_bits();
                for (out, [first, second]) in out.iter_mut().zip(values) {
                    // With a condition instead of masks, the compiler gives up
                    // on vector instructions.
                    for i in 0..BATCH {
                        out[i] = f32::from_bits(
                            (first[i].to_bits() & is_first[i])
                                | (second[i].to_bits() & is_second[i])
                                | (missing & is_missing[i]),
                        );
                    }
                }
            }
            Layout::Rows(rows) => {
                for i in 0..BATCH {
                    let row = &rows[alleles.cells[i] as usize * self.populations..];
                    let is_missing = alleles.observed[i] == 0;
                    for (out, &value) in out.iter_mut().zip(row) {
                        out[i] = if is_missing { missing } else { value };
                    }
                }
            }
        }
    }
}
