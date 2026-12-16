# Validation

## Exact posterior

`tests/posterior.rs` compares the sampler with the exact posterior on a data set
of four individuals and four loci, for eight combinations of the models. The
reference draws all parameters from the prior and weights them by the likelihood.
It follows the definition of the models and shares no code with the sampler.

The test compares the mean ancestry shared by each pair of individuals and the
means of the concentration, drift and similarity. Deliberate bugs in the prior of
the migrants, the drift, the concentration and the proposals make it fail.

## STRUCTURE

`validation/compare_with_structure.py` simulates data and runs popstrata and
STRUCTURE 2.3.4 with the same priors: 150 individuals, three populations, 5,000
iterations of burn-in and 20,000 samples, and three seeds for each program.

The table has the root mean square distance between the ancestries and those of
the first run of STRUCTURE. The distance between runs of STRUCTURE shows how much
comes from the seed.

| Model | Loci | Other runs of STRUCTURE | popstrata |
| :-- | --: | --: | --: |
| Admixed, correlated | 300 | 0.010 to 0.011 | 0.009 to 0.010 |
| Admixed, independent | 300 | 0.005 | 0.005 |
| Single, correlated | 100 | 0.000 to 0.001 | 0.001 |
| Single, independent | 100 | 0.001 to 0.002 | 0.000 to 0.001 |
| Origin, no missing data | 100 | 0.001 | 0.001 |
| Origin, 2% of missing alleles | 100 | 0.000 | 0.004 to 0.005 |
| Admixed, weak structure | 100 | 0.022 to 0.025 | 0.029 to 0.068 |
| Admixed, hint, weak structure | 100 | 0.059 to 0.079 | 0.094 to 0.116 |
| Single, hint, weak structure | 100 | 0.005 to 0.018 | 0.020 to 0.021 |

In the first five rows, the two programs agree as well as two runs of the same
program. Drift, concentration and likelihood agree too.

The other rows differ:

- **Origin with missing alleles.** STRUCTURE uses a wrong share if one allele of
  the genotype is missing. Without missing data, the difference disappears.
- **Hint.** The similarity is lower in popstrata: 0.17 and not 0.45 to 0.68 in
  the single model. With three groups of 50 individuals, each one from its own
  population, the exact mean of the similarity is 0.12. A sampler with the fixed
  steps of the paper gives 0.45 to 0.49. The error against the simulated
  ancestries is similar: 0.152 and not 0.143 to 0.148 in the single model, and
  0.138 to 0.146 against 0.130 to 0.145 in the admixed one.
- **Weak structure.** The posterior has several modes. Here popstrata is closer to
  the simulated ancestries, with an error of 0.216 to 0.227 against 0.237 to
  0.240, but this is a single data set.

## Prior of the drift

With the default prior of STRUCTURE (mean 0.01, standard deviation 0.05),
popstrata missed the weak structure with many seeds. With the default here (0.05
and 0.05), 12 of 12 seeds found it in two data sets. In two data sets without
structure, both priors give equal shares to all populations, and in two with
strong structure the results are the same.

## Number of populations

With 200 loci, `ln_evidence` was highest at K = 3 for data with three populations,
and at K = 1 for data without structure, for K from 1 to 5 and three seeds.

## Speed

With one thread, popstrata took about 60% of the time of STRUCTURE in the
admixed models, 35% to 45% in the single ones, and 90% in the origin model. The
gain with more threads was not measured in an idle machine yet.
