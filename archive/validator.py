# simulator/perf/validator.py

"""
Validator for analytical predictor vs simulation.

Compares:

1. Predicted TTFT
2. Predicted Latency
3. Predicted Throughput

Against simulator outputs.

Produces:

- MAE
- MAPE
- RMSE
- Scenario tables
"""

import math

from simulator.perf.predictor import (
    ServingPredictor
)


class PredictorValidator:
    def __init__(self):
        self.predictor = ServingPredictor()

        self.rows = []


    # add one scenario result

    def add_result(
        self,
        scenario_name,
        prompt_tokens,
        output_tokens,
        queue_depth,
        batch_size,
        num_gpus,
        sim_ttft,
        sim_latency,
        sim_throughput
    ):
        pred = self.predictor.predict_request(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            queue_depth=queue_depth,
            batch_size=batch_size,
            num_gpus=num_gpus
        )

        row = {
            "scenario":
                scenario_name,

            "prompt":
                prompt_tokens,

            "output":
                output_tokens,

            "queue":
                queue_depth,

            "batch":
                batch_size,

            "gpus":
                num_gpus,

            # simulator
            "sim_ttft":
                sim_ttft,

            "sim_latency":
                sim_latency,

            "sim_throughput":
                sim_throughput,

            # predicted
            "pred_ttft":
                pred["ttft"],

            "pred_latency":
                pred["latency"],

            "pred_throughput":
                pred["throughput"]
        }

        self.rows.append(row)


    # helpers

    def mae(
        self,
        actual,
        predicted
    ):
        if not actual:
            return 0.0

        err = 0.0

        for a, p in zip(actual, predicted):
            err += abs(a - p)

        return err / len(actual)

    def rmse(
        self,
        actual,
        predicted
    ):
        if not actual:
            return 0.0

        err = 0.0

        for a, p in zip(actual, predicted):
            err += (a - p) ** 2

        return math.sqrt(
            err / len(actual)
        )

    def mape(
        self,
        actual,
        predicted
    ):
        if not actual:
            return 0.0

        err = 0.0
        count = 0

        for a, p in zip(actual, predicted):

            if a == 0:
                continue

            err += abs(
                (a - p) / a
            )

            count += 1

        if count == 0:
            return 0.0

        return (
            err / count
        ) * 100.0


    # evaluate one metric

    def evaluate_metric(
        self,
        sim_key,
        pred_key
    ):
        actual = [
            row[sim_key]
            for row in self.rows
        ]

        predicted = [
            row[pred_key]
            for row in self.rows
        ]

        return {
            "MAE":
                self.mae(
                    actual,
                    predicted
                ),

            "RMSE":
                self.rmse(
                    actual,
                    predicted
                ),

            "MAPE":
                self.mape(
                    actual,
                    predicted
                )
        }


    # full report

    def report(self):
        if not self.rows:
            return {}

        return {
            "ttft":
                self.evaluate_metric(
                    "sim_ttft",
                    "pred_ttft"
                ),

            "latency":
                self.evaluate_metric(
                    "sim_latency",
                    "pred_latency"
                ),

            "throughput":
                self.evaluate_metric(
                    "sim_throughput",
                    "pred_throughput"
                )
        }

    # print summary

    def print_report(self):
        results = self.report()

        if not results:
            print(
                "No validation data."
            )
            return

        print(
            "\n========== "
            "PREDICTOR VALIDATION "
            "=========="
        )

        for metric in [
            "ttft",
            "latency",
            "throughput"
        ]:

            r = results[metric]

            print(
                f"\n{metric.upper()}"
            )

            print(
                f"MAE: "
                f"{r['MAE']:.4f}"
            )

            print(
                f"RMSE: "
                f"{r['RMSE']:.4f}"
            )

            print(
                f"MAPE: "
                f"{r['MAPE']:.2f}%"
            )

        print(
            "\n======================"
        )

    # raw rows

    def table(self):
        return self.rows