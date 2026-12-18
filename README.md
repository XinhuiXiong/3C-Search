# 3C-Search

This repository implements 3C-Search for the experiments in Section 5 of the following paper.

> *Curvilinear search via constraint curvature*
> 
> Xinhui Xiong, Bin Gao, and P.-A. Absil
> 
> <https://arxiv.org/abs/2612.29158>

## Repository Layout

```text
orthogonality/   Weighted orthogonal Procrustes, including the zero-acceleration variant
fixed_rank/      Weighted fixed-rank matrix approximation
bounded_rank/    Weighted bounded-rank approximation with a skew penalty
```

## Dependencies

Python 3.11, NumPy, and SciPy.

## Get Started

From the repository root, install the dependencies and run any of the three examples.

```sh
python -m pip install -r requirements.txt
python -m orthogonality.run
python -m fixed_rank.run
python -m bounded_rank.run
```

Each run writes its trajectory (`history.csv`) and summary (`summary.csv`) to a new directory under `results/<example>/`.

## Authors

- Xinhui Xiong (AMSS, China)

## Copyright

Copyright (C) 2026, Xinhui Xiong, Bin Gao, P.-A. Absil.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see http://www.gnu.org/licenses/
