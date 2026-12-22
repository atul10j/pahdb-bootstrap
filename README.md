# pahdb-bootstrap

Fits PAH emission spectra with the template matrix of [pyPAHdb](https://github.com/PAHdb/pyPAHdb) and gives ranges for the
charge and size fractions.

pyPAHdb fits a spectrum with precomputed emission spectra from the NASA Ames PAH IR Spectroscopic Database and returns the
fractions of neutral and ionised, small and large PAHs. This script does the same fit and adds a bootstrap: the best model
plus its residuals, multiplied by random normal numbers, is fitted again many times. The spread of the results shows how
well the spectrum constrains each fraction.

![Fit of a synthetic mixture](https://raw.githubusercontent.com/atul10j/pahdb-bootstrap/main/example.png)

## Install

Python 3.9 or later:

```
pip install pahdb-bootstrap
```

The template matrix is not included. Install pyPAHdb and run it once; it downloads a file `precomputed_v*.pkl` into its
`resources` folder.

## Use

```
pahdb-bootstrap matrix path/to/pypahdb/resources/precomputed_v4.00-alpha.pkl --out matrix.npz
pahdb-bootstrap fit pah_spectrum.dat --matrix matrix.npz --z 0.005 --draws 100 --jobs 4 --out results
```

The input has two columns: observed wavelength (µm) and flux density in any unit linear in F_ν. Subtract the
continuum and the emission lines first, and correct for extinction if it matters.

In a copy of this repository, `python example.py` runs both steps with a small made-up matrix, so it needs no PAHdb data.

## Notes

- Size classes are those of pyPAHdb: small up to 50 carbon atoms, medium 51-70, large above 70.
- "error" is the integral of |fit − data| divided by the integral of the data, as in pyPAHdb.
- The ranges cover the misfit between data and model. They do not cover errors of the continuum subtraction or of the database itself.
- One fit takes a few seconds with the full matrix (about 7500 species in version 4.00-alpha).
- Open only matrix files that pyPAHdb downloaded: Python pickles can run code when they are loaded.

## References

Please cite pyPAHdb and the database when you use this script:
[Shannon & Boersma (2018)](https://doi.org/10.25080/Majora-4af1f417-00f),
[Ricca et al. (2025)](https://doi.org/10.3847/1538-4365/ae1c38) and the other papers listed in the pyPAHdb README.

## Tests

```
git clone https://github.com/atul10j/pahdb-bootstrap.git
cd pahdb-bootstrap
pip install -e ".[test]"
pytest
```

## Author

Atul Kumar Singh. This is an independent script, not part of the PAHdb project.

## License

MIT, see `LICENSE`.
