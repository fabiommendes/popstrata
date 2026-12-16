# Configuration

A run needs one TOML file. Only `data.genotypes` and `model.populations` are
required. An unknown setting is an error. Relative paths start at the folder of
the file.

```toml
[data]
genotypes = "panel.bed"     # .bed (with .bim and .fam), .csv or .tsv
groups = "groups.csv"       # optional

[model]
populations = 3
ancestry = "admixed"        # or "single"
frequencies = "correlated"  # or "independent"
groups = "ignored"          # or "origin" or "hint"

[admixture]
concentration = 1.0         # small: little admixture
estimate = true             # false: keep the value above
max_concentration = 10.0

[frequencies]
allele_prior = 1.0
drift_mean = 0.05
drift_sd = 0.05
learn_from = "everyone"     # or "grouped"

[origin]                    # for groups = "origin"
migration_rate = 0.05
generations = 2

[hint]                      # for groups = "hint"
similarity = 1.0            # starting value
max_similarity = 20.0

[run]
burn_in = 10000
iterations = 20000
seed = 42                   # optional
threads = 0                 # 0: all processors

[output]
directory = "results"
interval = 0.9
trace_every = 10
```

The values are the defaults, except in `data`, `model.populations` and `seed`.
[model.md](model.md) explains what each model assumes.

The Python function `infer` takes the same settings (see [python.md](python.md)).

The options `--populations`, `--seed`, `--threads` and `--output` replace the
values of the file. They help to run several values of K:

```sh
for k in 1 2 3 4 5; do popstrata run.toml -k $k -o results/k$k; done
```

## Genotypes

A `.csv` or `.tsv` table has one individual per line and one locus per column.
The first column is `individual`. The alleles are any text, separated by `/`. A
missing allele is `.`, and an empty cell is a missing genotype. All genotypes
have the same number of alleles.

```
individual,rs123,D7S820
ana,A/G,10/11
bia,G/G,
caio,./G,9/11
```

## Groups

The table has the columns `individual` and `group`. Individuals that have an
empty group, or that are not in the table, belong to no group.

```
individual,group
ana,north
bia,south
caio,
```

What the groups do depends on `model.groups`:

- `"ignored"`: nothing. They only go to the output.
- `"origin"`: each group is a population, and a few members can be migrants. Use
  it to classify individuals with a reference panel: the members of the panel
  have a group and the other individuals do not. With `migration_rate = 0`, the
  origin of the panel is certain. With `learn_from = "grouped"`, the individuals
  without a group do not change the allele frequencies.
- `"hint"`: members of a group tend to have similar ancestries. Use it if the
  data has too little information to show the structure.

## Results

| File | Content |
| :-- | :-- |
| `summary.toml` | Evidence, likelihood, mean of each parameter, seed and settings |
| `ancestry.csv` | Share of each population in each individual, and its credible interval. With `ancestry = "single"`, it is the probability that the individual comes from the population |
| `frequencies.csv` | Mean allele frequencies |
| `origins.csv` | With `groups = "origin"`: probability of each migrant ancestor. The line without a migrant is the probability of having none |
| `trace.csv` | Parameters along the run, to check the convergence |
