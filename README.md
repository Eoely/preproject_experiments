# experiments

Tests of FUGW ([Thual et al. 2022](https://arxiv.org/abs/2206.09398)) on fsaverage meshes, where
the right answer is known.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

nilearn downloads the meshes into `~/nilearn_data` the first time they are used.

## Tests

```bash
.venv/bin/jupyter lab shuffled_self_test.ipynb   # fsaverage3 against a shuffled copy of itself, with plots
.venv/bin/python shuffled_self_test.py           # the same test, printing only the numbers
.venv/bin/jupyter lab eps_rho_grid.ipynb         # the same test for 4 values of ε and 3 of ρ, beside Fig. 4
```
