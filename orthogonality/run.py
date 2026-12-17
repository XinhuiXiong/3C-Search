"""Run the curved and straight paths on the same Procrustes instance."""

from experiment import save_run
from .problem import make_problem
from .solver import solve


def main():
    instance = dict(n=4096, p=128, condition=100, seed=11)
    settings = dict(rho=10.0, safe_radius=0.5, tolerance=1e-6,
                    feasibility_tolerance=1e-10, time_limit=180.0, max_steps=10000)
    problem = make_problem(**instance)
    for curvature, name in ((True, "c3"), (False, "c3_straight")):
        history, status = solve(problem, curvature=curvature, **settings)
        save_run("orthogonality", name, history, status,
                 dict(**instance, **settings, curvature=curvature))


if __name__ == "__main__":
    main()
