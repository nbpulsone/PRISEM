import argparse
import csv
import math
from pathlib import Path


METRICS = (
    # "avg sim inference energy (J)",
    # "sum sim inferences energy (J)",
    "avg llm inference energy (J)",
    "sum llm inferences energy (J)",
)


def read_energy_metrics(csv_path):
    with csv_path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or not {"metric", "value"}.issubset(reader.fieldnames):
            raise ValueError("{} must have 'metric' and 'value' columns".format(csv_path))

        values = {}
        for row in reader:
            metric = (row.get("metric") or "").strip()
            value = (row.get("value") or "").strip()
            if not metric or not value:
                raise ValueError("{} contains a row with an empty metric or value".format(csv_path))
            if metric in values:
                raise ValueError("{} contains duplicate metric {!r}".format(csv_path, metric))
            try:
                numeric_value = float(value)
            except ValueError:
                raise ValueError(
                    "{} has a non-numeric value for {!r}: {!r}".format(csv_path, metric, value)
                )
            if not math.isfinite(numeric_value):
                raise ValueError(
                    "{} has a non-finite value for {!r}: {!r}".format(csv_path, metric, value)
                )
            values[metric] = value

    missing_metrics = [metric for metric in METRICS if metric not in values]
    if missing_metrics:
        raise ValueError(
            "{} is missing required metric(s): {}".format(csv_path, ", ".join(missing_metrics))
        )
    return values


def summarize(directory):
    rows = []
    for index in range(1, 26):
        filename = "t{}.csv".format(index)
        csv_path = directory / filename
        if not csv_path.is_file():
            raise ValueError("Required file not found: {}".format(csv_path))

        values = read_energy_metrics(csv_path)
        rows.append([filename] + [values[metric] for metric in METRICS])

    averages = [
        sum(float(row[column_index]) for row in rows) / len(rows)
        for column_index in range(1, len(METRICS) + 1)
    ]

    summary_path = directory / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(["file"] + list(METRICS))
        writer.writerows(rows)
    return summary_path, averages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing t1.csv through t25.csv")
    args = parser.parse_args()

    if not args.directory.is_dir():
        parser.error("not a directory: {}".format(args.directory))

    try:
        summary_path, averages = summarize(args.directory)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print("Wrote {}".format(summary_path))
    for metric, average in zip(METRICS, averages):
        print("Average {}: {}".format(metric, average))


if __name__ == "__main__":
    main()
