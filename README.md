# popstrata

Infers population structure and admixture from multilocus genotypes, with the
Bayesian models of the program STRUCTURE.

It is a new implementation in Rust, written from the papers, with its own file
formats. If you know STRUCTURE, start at
[docs/structure-mapping.md](docs/structure-mapping.md).

- Admixed individuals, or a single population for each one.
- Independent or correlated allele frequencies.
- Sampling groups as the origin of the individuals, to find migrants or to
  classify individuals with a reference panel, or as a hint when the data has
  little information.
- Credible intervals of the ancestries.
- Parallel and reproducible runs.

It does not have the linkage model and the recessive alleles of STRUCTURE.

## Use

```sh
pip install popstrata
```

The package has the compiled program and a Python module, so it does not need
Rust. To build only the program, run `cargo install --path .`.

Write a file `run.toml`:

```toml
[data]
genotypes = "panel.bed"

[model]
populations = 3
```

Then run it:

```sh
popstrata run.toml
```

The results go to the folder `results`. Run it again with other seeds, as a
chain can get stuck: `popstrata run.toml --seed 2 -o results2`.

## Use in Python

```python
import numpy as np
import popstrata

# Individuals, loci and the two copies of each one. -1 is a missing allele.
genotypes = np.random.default_rng(1).integers(0, 2, size=(20, 100, 2))
result = popstrata.infer(genotypes, 3, seed=1, burn_in=1000, iterations=1000)
result.ancestry     # share of each population in each individual
result.ln_evidence  # to compare numbers of populations
```

[docs/python.md](docs/python.md) has more examples.

## Documentation

- [Python](docs/python.md): genotypes, groups and results as arrays.
- [Configuration](docs/configuration.md): settings, input and output files.
- [Model and sampler](docs/model.md).
- [Coming from STRUCTURE](docs/structure-mapping.md).
- [Validation](docs/validation.md): comparison with the exact posterior and with
  STRUCTURE.

## License

GPL-3.0-or-later.
