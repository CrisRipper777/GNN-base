"""Logger for aggregating results across multiple runs."""

import numpy as np
import logging

log = logging.getLogger(__name__)


class RunLogger:
    """Collects results from multiple runs and reports mean ± std."""

    def __init__(self):
        self.results = []

    def add_run(self, result: dict):
        """Add result dict from a single run."""
        self.results.append(result)

    def summary(self, task_name: str, model_name: str, dataset_name: str) -> dict:
        """Print and return aggregated results.

        Returns:
            Dict of {metric_name: (mean, std)}.
        """
        if len(self.results) == 0:
            log.warning("No results to summarize.")
            return {}

        n_runs = len(self.results)
        metrics = self.results[0].keys()
        summary = {}

        print("\n" + "=" * 60)
        print(f"[{task_name.upper()} Task] Final Results")
        print(f"Model: {model_name} | Dataset: {dataset_name} | Runs: {n_runs}")
        print("=" * 60)

        log.info("=" * 60)
        log.info(f"[{task_name.upper()} Task] Final Results")
        log.info(f"Model: {model_name} | Dataset: {dataset_name}")

        for metric in metrics:
            values = [r[metric] for r in self.results]
            mean = np.mean(values)
            std = np.std(values)
            summary[metric] = (mean, std)

            # Print as percentage for readability
            print(f"  {metric}: {mean * 100:.2f} ± {std * 100:.2f}")
            log.info(f"  {metric}: {mean * 100:.2f} ± {std * 100:.2f}")

        print(f"  Individual values: {self.results}")
        print("=" * 60)
        log.info("=" * 60)

        return summary
