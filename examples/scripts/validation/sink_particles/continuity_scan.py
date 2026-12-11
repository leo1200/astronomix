"""
Continuity scans of the sink particles on the collapse setups.

For three setups of ``hard_baseline.py``, the outputs of a fixed-step run are
recorded for ``NUM_VALUES`` values of the input of the gradients, spread
evenly over ±``RELATIVE_RANGE`` of its value, with the hard limit of the
widths and with the default (smooth) widths:

* ``bonnor_ebert_offset``: the offset of the sphere's centre from the cell
  centre;
* ``rotating_core``: the rotation rate;
* ``turbulent_cluster``: the Mach number.

Each run ends at the time of the comparison at the end of the run of the hard
baseline, with its fixed steps, so the hard baseline must have run first
(``python hard_baseline.py --setups <setup>``). The hard scheme can jump where
a formation decision flips; the smooth scheme must not. A jump shows as one
step between neighbouring values that holds most of the change of the output
over the scan.

Each setup writes ``results/continuity/<setup>.npz`` and a plot,
``<setup>.png``; ``results/continuity/report.md`` gathers, for
every scan, output and scheme, the largest step between neighbouring values as
a share of the output's range over the scan, and the largest slope.

A refined scan takes an explicit range of the input and a label, and writes
``<setup>_<label>.npz`` and ``.png``; scanning the interval between two
neighbouring values of a coarser scan tells a jump, which stays in one step,
from a steep ramp, which spreads over the finer values.

    python continuity_scan.py                                # every setup
    python continuity_scan.py --setups rotating_core
    python continuity_scan.py --setups bonnor_ebert_offset --schemes smooth \
        --range 0.24971106 0.24973618 --label refined
"""

# ==== GPU selection ====
import os

if os.environ.get("CUDA_VISIBLE_DEVICES") is None and os.environ.get("JAX_PLATFORMS") != "cpu":
    from autocvd import autocvd

    autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# general
import argparse
import time

# jax
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# numerics
import numpy as np

# plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# validation setups and runs
from hard_baseline import (
    CASES,
    HARD_LIMIT,
    RESULTS,
    STEPS_PER_SEGMENT,
    _input_name,
    _input_value,
    _output_function,
)

#: The setups that are scanned.
SCANNED_SETUPS = ("bonnor_ebert_offset", "rotating_core", "turbulent_cluster")

#: The number of values of the input.
NUM_VALUES = 200

#: The half-width of the scan, relative to the value of the input.
RELATIVE_RANGE = 0.01

#: The widths of the two schemes.
SCHEMES = {"hard": HARD_LIMIT, "smooth": {}}

CONTINUITY_RESULTS = RESULTS / "continuity"


def scan(name: str, values: np.ndarray, schemes: list[str]) -> dict:
    """
    Run a setup at every value of a scan, with the given schemes.

    Args:
        name: The name of the setup in ``CASES``.
        values: The values of the input.
        schemes: The names of the schemes in ``SCHEMES``.

    Returns:
        The name of the setup, the values of the input, the outputs of each
        scheme, shape (num_values, num_outputs), the end time, the number of
        steps and the wall time of each scheme.
    """
    case = CASES[name]
    hard = dict(np.load(RESULTS / f"{name}.npz"))
    end_time = float(hard["comparison_end_time"][-1])
    num_steps = int(hard["comparison_num_steps"][-1])

    result = dict(setup=name, values=values, end_time=end_time, num_steps=num_steps)
    for scheme in schemes:
        sink_options = SCHEMES[scheme]
        forward = jax.jit(
            _output_function(case, end_time, num_steps // STEPS_PER_SEGMENT, sink_options)
        )
        start = time.perf_counter()
        outputs = np.stack(
            [
                np.asarray(jax.block_until_ready(forward(jnp.asarray(value))))
                for value in values
            ]
        )
        result[f"{scheme}_outputs"] = outputs
        result[f"{scheme}_wall_time"] = time.perf_counter() - start
        print(f"{name}: {scheme} scan done in {result[f'{scheme}_wall_time']:.0f} s", flush=True)
    return result


def _step_statistics(values: np.ndarray, outputs: np.ndarray) -> tuple[float, float]:
    """
    The largest step between neighbouring values of an output, as a share of
    its range over the scan, and the largest slope.

    Args:
        values: The values of the input, shape (num_values,).
        outputs: One output at every value, shape (num_values,).

    Returns:
        ``(largest_step_share, largest_slope)``; the share is 0 for a constant
        output.
    """
    steps = np.abs(np.diff(outputs))
    output_range = outputs.max() - outputs.min()
    share = float(steps.max() / output_range) if output_range > 0.0 else 0.0
    return share, float(np.max(steps / np.diff(values)))


def _setup_name(path, data: dict) -> str:
    """The setup of a scan file: stored in it, or its file name for a scan
    over the default range."""
    return str(data["setup"]) if "setup" in data else path.stem


def _schemes_in(data: dict) -> list[str]:
    """The schemes a scan ran."""
    return [scheme for scheme in SCHEMES if f"{scheme}_outputs" in data]


def plot(path, data: dict) -> None:
    """Plot every output of a scan against the input, for each scheme it
    ran, next to its data file."""
    case = CASES[_setup_name(path, data)]
    figure, axes = plt.subplots(
        1,
        len(case.output_names),
        figsize=(5.0 * len(case.output_names), 4.0),
        constrained_layout=True,
    )
    for output, (axis, output_name) in enumerate(zip(np.atleast_1d(axes), case.output_names)):
        for scheme in _schemes_in(data):
            axis.plot(
                data["values"],
                data[f"{scheme}_outputs"][:, output],
                ".-",
                markersize=2,
                linewidth=0.8,
                label=scheme,
            )
        axis.set_xlabel(_input_name(case).strip("`"))
        axis.set_ylabel(output_name)
        axis.legend()
    figure.suptitle(f"{case.title}, t = {float(data['end_time']):.4g}")
    figure.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(figure)


def write_report() -> None:
    """Gather the step statistics of every scan into ``report.md``."""
    lines = [
        "# Continuity scans of the sink particles",
        "",
        "Generated by `continuity_scan.py`: fixed-step runs to the end time of the last "
        "gradient comparison of the hard baseline, at evenly spread values of the input, "
        f"by default {NUM_VALUES} values over ±{RELATIVE_RANGE:.0%} of its value. The "
        "largest step is the largest change of the output between neighbouring values, as "
        "a share of the output's range over the scan; a jump holds most of the range in one "
        "step, while a smooth output changes by about 1/(number of values − 1) of its range "
        "per step where it varies evenly.",
        "",
        "| scan | input range | values | output | scheme | output range | largest step "
        "| largest slope |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for path in sorted(CONTINUITY_RESULTS.glob("*.npz")):
        data = dict(np.load(path))
        case = CASES[_setup_name(path, data)]
        values = data["values"]
        for output, output_name in enumerate(case.output_names):
            for scheme in _schemes_in(data):
                outputs = data[f"{scheme}_outputs"][:, output]
                share, slope = _step_statistics(values, outputs)
                lines.append(
                    f"| {path.stem} | {values[0]:.10g} to {values[-1]:.10g} | {values.size} "
                    f"| {output_name} | {scheme} "
                    f"| {outputs.min():.6g} to {outputs.max():.6g} "
                    f"| {share:.3f} | {slope:.4g} |"
                )
    (CONTINUITY_RESULTS / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--setups",
        nargs="+",
        choices=list(SCANNED_SETUPS),
        default=list(SCANNED_SETUPS),
    )
    parser.add_argument("--schemes", nargs="+", choices=list(SCHEMES), default=list(SCHEMES))
    parser.add_argument(
        "--range",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="scan the input from LOW to HIGH instead of ±RELATIVE_RANGE of its value",
    )
    parser.add_argument("--num-values", type=int, default=NUM_VALUES)
    parser.add_argument(
        "--label",
        help="written into the file names, after the setup; needed with --range",
    )
    arguments = parser.parse_args()
    if arguments.range is not None and arguments.label is None:
        parser.error("--range needs a --label, so that the default scan is not overwritten")
    CONTINUITY_RESULTS.mkdir(parents=True, exist_ok=True)
    for name in arguments.setups:
        if arguments.range is None:
            values = _input_value(CASES[name]) * (
                1.0 + np.linspace(-RELATIVE_RANGE, RELATIVE_RANGE, arguments.num_values)
            )
        else:
            values = np.linspace(*arguments.range, arguments.num_values)
        data = scan(name, values, arguments.schemes)
        stem = name if arguments.label is None else f"{name}_{arguments.label}"
        path = CONTINUITY_RESULTS / f"{stem}.npz"
        np.savez(path, **data)
        plot(path, data)
    write_report()
    print(f"report: {CONTINUITY_RESULTS / 'report.md'}")


if __name__ == "__main__":
    main()
