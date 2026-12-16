# Coming from STRUCTURE

This page maps the parameters of STRUCTURE 2.3.4 (`mainparams` and
`extraparams`) to the settings of popstrata. The models are the same, except
where the page says otherwise. The file formats and the names are not.
[configuration.md](configuration.md) describes all settings.

## Example

STRUCTURE:

```
#define MAXPOPS    3
#define BURNIN     10000
#define NUMREPS    20000
#define INFILE     panel.str
#define OUTFILE    out
#define NUMINDS    200
#define NUMLOCI    1000
#define NOADMIX    0
#define FREQSCORR  1
#define INFERALPHA 1
#define LOCPRIOR   1
#define LOCISPOP   1
```

popstrata:

```toml
[data]
genotypes = "panel.csv"
groups = "groups.csv"

[model]
populations = 3
groups = "hint"

[run]
burn_in = 10000
iterations = 20000

[output]
directory = "out"
```

## Data

| STRUCTURE | popstrata |
| :-- | :-- |
| `INFILE` | `data.genotypes` |
| `OUTFILE` | `output.directory`, a folder with one file for each kind of result |
| `NUMINDS`, `NUMLOCI`, `PLOIDY` | Read from the data |
| `LABEL`, `MARKERNAMES` | Always present |
| `MISSING` | `.` or an empty cell in tables; the PLINK code in `.bed` files |
| `ONEROWPERIND`, `EXTRACOLS`, `PHENOTYPE` | Not needed: the tables have a fixed format |
| `POPDATA`, `LOCDATA`, `LOCISPOP` | The `group` column of the file in `data.groups` |
| `POPFLAG` | An empty `group` is the same as a flag of 0 |
| `RECESSIVEALLELES`, `NOTAMBIGUOUS` | Not supported |
| `MAPDISTANCES`, `PHASED`, `PHASEINFO`, `MARKOVPHASE` | Not supported: they belong to the linkage model |

## Model

| STRUCTURE | popstrata |
| :-- | :-- |
| `MAXPOPS` | `model.populations`, or `--populations` |
| `NOADMIX=0` | `model.ancestry = "admixed"` |
| `NOADMIX=1` | `model.ancestry = "single"` |
| `FREQSCORR=1` | `model.frequencies = "correlated"` |
| `FREQSCORR=0` | `model.frequencies = "independent"` |
| `USEPOPINFO=1` | `model.groups = "origin"` |
| `LOCPRIOR=1` | `model.groups = "hint"` |
| `LINKAGE`, `SITEBYSITE` | Not supported |
| `ONEFST` | Not supported: each population has its own drift |
| `POPALPHAS` | Not supported. With `groups = "hint"`, each population has its own concentration, as in STRUCTURE |
| `INFERLAMBDA`, `POPSPECIFICLAMBDA` | Not supported: `frequencies.allele_prior` is fixed |

## Priors

| STRUCTURE | popstrata |
| :-- | :-- |
| `ALPHA` | `admixture.concentration` |
| `INFERALPHA` | `admixture.estimate` |
| `ALPHAMAX` | `admixture.max_concentration` |
| `UNIFPRIORALPHA`, `ALPHAPRIORA`, `ALPHAPRIORB` | The prior is always uniform |
| `LAMBDA` | `frequencies.allele_prior` |
| `FPRIORMEAN`, `FPRIORSD` | `frequencies.drift_mean`, `frequencies.drift_sd` (the default mean is 0.05 and not 0.01, see [model.md](model.md)) |
| `PFROMPOPFLAGONLY` | `frequencies.learn_from = "grouped"` |
| `GENSBACK` | `origin.generations` |
| `MIGRPRIOR` | `origin.migration_rate` |
| `LOCPRIORINIT` | `hint.similarity` |
| `MAXLOCPRIOR` | `hint.max_similarity` |
| `STARTATPOPINFO` | Not supported. With `groups = "origin"`, the chain starts at the groups |

## Run

| STRUCTURE | popstrata |
| :-- | :-- |
| `BURNIN` | `run.burn_in` |
| `NUMREPS` | `run.iterations` |
| `SEED`, `RANDOMIZE` | `run.seed`. Without it, each run is different |
| `ALPHAPROPSD`, `LOCPRIORSTEP` | Not needed: the proposals adapt during the burn-in |
| `METROFREQ` | Not needed: fixed at 10 |
| `ADMBURNIN` | Not needed: the first half of `run.burn_in`. In STRUCTURE, it is 2,500 for any `BURNIN` |

## Output

| STRUCTURE | popstrata |
| :-- | :-- |
| `Inferred ancestry of individuals` | `ancestry.csv` |
| `ANCESTDIST`, `ANCESTPINT` | Always written to `ancestry.csv`; the probability is `output.interval` |
| `NUMBOXES` | Not needed |
| Migrant probabilities of `USEPOPINFO` | `origins.csv` |
| `Estimated Allele Frequencies in each cluster` | `frequencies.csv` |
| `Estimated Ln Prob of Data` | `ln_evidence` in `summary.toml` |
| `Mean value of ln likelihood` | `ln_likelihood_mean` |
| `Variance of ln likelihood` | `ln_likelihood_variance` |
| `Mean value of alpha` | `parameters.concentration` |
| `Mean value of Fst_k` | `parameters."drift.population_k"` |
| `Mean value of r` | `parameters.similarity` |
| `COMPUTEPROB`, `PRINTLIKES`, `UPDATEFREQ` | Always written to `trace.csv`, every `output.trace_every` iterations |
| `PRINTNET`, `PRINTQSUM`, `PRINTLAMBDA`, `PRINTQHAT`, `INTERMEDSAVE`, `ECHODATA` | Not supported |

## Names in the papers

| Symbol | popstrata |
| :-- | :-- |
| K | populations |
| Q, `q` | ancestry, shares |
| P, `p` | allele frequencies |
| P_A | ancestral frequencies |
| F_k | drift |
| alpha | concentration |
| lambda | allele prior |
| nu | migration rate |
| G | generations |
| r (Hubisz et al.) | similarity |
| gamma, eta (Hubisz et al.) | overall proportions |

## Results that differ

`validation/compare_with_structure.py` runs both programs on the same data.
[validation.md](validation.md) has the results. Two models do not agree:

- **`groups = "hint"`**: popstrata gives a lower similarity. STRUCTURE moves
  the proportions of each group in fixed steps, which do not reach values close
  to zero. Its similarity is then too high if each group comes from a single
  population. The ancestries change little.
- **`groups = "origin"` with missing data**: if one of the two alleles of a
  genotype is missing, STRUCTURE gives the migrant twice its share of the
  remaining allele, or ignores it, depending on which allele is missing.
  popstrata uses the right share.
