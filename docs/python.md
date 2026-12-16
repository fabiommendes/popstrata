# Python

```sh
pip install popstrata
```

The module has one function, `infer`. It takes arrays and returns arrays, and
writes no files. With the same seed it gives the same results as the
program, if the alleles have the same codes: the program numbers the alleles of a
`.csv` file in the order that they appear.

```python
import popstrata

result = popstrata.infer(genotypes, 3, seed=1)
result.ancestry
```

## Genotypes

An array of integers with the shape (individuals, loci, ploidy). Each allele is a
code from 0 to 254, and a negative number is a missing allele. The codes of a
locus mean nothing: their order has no effect on the model. It changes the random
numbers of each allele, so a run with other codes is like a run with another seed.

If the data has the number of copies of one allele (0, 1 or 2, and -1 for missing),
convert it first:

```python
genotypes = np.stack([counts > 0, counts > 1], axis=2).astype(int)
genotypes[counts < 0] = -1
```

## Settings

The arguments `burn_in`, `iterations`, `seed` and `threads` are the settings of
the section `run`. The argument `settings` has the other ones, with the names of
[configuration.md](configuration.md):

```python
popstrata.infer(
    genotypes,
    3,
    settings={
        "model": {"ancestry": "single", "frequencies": "independent"},
        "output": {"interval": 0.95, "trace_every": 100},
    },
)
```

## Groups

`groups` has the name of the sampling group of each individual, or `None`.
This classifies individuals with a reference panel:

```python
result = popstrata.infer(
    genotypes,
    2,
    groups=["north"] * 20 + ["south"] * 20 + [None] * 5,
    settings={
        "model": {"groups": "origin"},
        "origin": {"migration_rate": 0.0},
        "frequencies": {"learn_from": "grouped"},
    },
)
result.populations  # ["north", "south"]
```

## Several runs

A chain can get stuck, so compare some seeds:

```python
runs = [popstrata.infer(genotypes, 3, seed=seed) for seed in range(5)]
best = max(runs, key=lambda run: run.ln_evidence)
```

Other Python threads run during `infer`, and it uses all processors unless
`threads` says otherwise. Ctrl+C stops it.

## Progress

`progress` receives the number of finished iterations and the total, about ten
times per second:

```python
popstrata.infer(genotypes, 3, progress=lambda done, total: print(done, "/", total))
```

## Results

| Attribute | Shape | Content |
| :-- | :-- | :-- |
| `ancestry` | individuals, populations | Share of each population. With `"single"` ancestry, the probability of each one |
| `intervals` | individuals, populations, 2 | Credible intervals of the shares, or `None` with `"single"` |
| `frequencies` | populations, loci, alleles | Allele frequencies, by code |
| `ancestral` | loci, alleles | Frequencies of the ancestral population, or `None` with `"independent"` |
| `populations` | | Names of the populations |
| `parameters` | | Mean of the other parameters |
| `origins` | | With groups as origins, the probability of each migrant ancestor |
| `trace` | | Parameters along the run, to check the convergence |
| `ln_evidence`, `ln_likelihood`, `ln_likelihood_variance` | | As in `summary.toml` |
| `seed` | | Seed of the run |
