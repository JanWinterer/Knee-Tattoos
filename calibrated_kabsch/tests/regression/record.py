"""Record the regression references: estimates.csv of every case in regression_cases.py.

    make regression-record          (or: .venv/bin/python calibrated_kabsch/tests/regression/record.py)

Run only when a milestone changes the estimator's results on purpose, and say so in docs/plan/PROGRESS.md.
The references were first recorded on the Mac before any code change of the sprint.
"""

import regression_cases


def main() -> None:
    for trial_name, run_name, estimates in regression_cases.run_cases():
        path = regression_cases.reference_path(trial_name, run_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        estimates.to_csv(path, index=False)
        print(
            f'{path.relative_to(regression_cases.REPO)}: {len(estimates)} frames, '
            f'status {estimates["status"].value_counts().to_dict()}'
        )


if __name__ == '__main__':
    main()
