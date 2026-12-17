"""Generate and solve the Section 5.2 instance."""

from experiment import save_run
from .problem import make_problem
from .solver import solve


def main():
    instance = dict(m=1152, n=960, rank=192, weight_ratio=40, seed=11,
                    tail_seed=12, noise=0.015)
    settings = dict(tolerance=1e-5, time_limit=120.0, max_steps=4000)
    problem = make_problem(**instance)
    solve(problem, max_steps=2)
    history, status = solve(problem, **settings)
    save_run("fixed_rank", "c3", history, status, dict(**instance, **settings))


if __name__ == "__main__":
    main()
