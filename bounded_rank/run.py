"""Generate and solve the Section 5.3 instance."""

from experiment import save_run
from .problem import make_problem
from .solver import solve


def main():
    instance = dict(n=1024, rank=256, weight_ratio=60, penalty=80.0,
                    seed=11, jitter=0.2)
    settings = dict(tolerance=1e-5, time_limit=240.0, max_steps=12000)
    problem = make_problem(**instance)
    solve(problem, max_steps=2)
    history, status = solve(problem, **settings)
    save_run("bounded_rank", "c3", history, status, dict(**instance, **settings))


if __name__ == "__main__":
    main()
