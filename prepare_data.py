"""Verify the OpenML file, reproduce policy splits, and optionally export annual rows."""

import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parent / "data"
SOURCE = "https://openml.org/data/v1/download/20649148/freMTPL2freq.arff"
RAW_SHA256 = "a45363e056e2ea56408b38eeb9d4d04d7f6c6982eb7a14ed5e807c7c71807cdd"
SPLIT_SHA256 = "97f5a6c479a529591e64034bea56ea8df7376bf4a57bbb32eec80fe8a6ee5f7c"
SEEDS = range(41, 46)
CALIBRATION = ((150, 10), (375, 25), (750, 50))


def verify(blob, expected, description):
    digest = hashlib.sha256(blob).hexdigest()
    if digest != expected:
        raise ValueError(f"{description} SHA-256 mismatch: {digest}")
    return digest


def save_or_verify(path, blob):
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"Existing file differs: {path}")
        return
    with path.open("xb") as handle:
        handle.write(blob)


def read_source(download):
    path = DATA / "freMTPL2freq.arff"
    if path.exists():
        blob = path.read_bytes()
    elif download:
        request = Request(SOURCE, headers={"Accept-Encoding": "gzip"})
        with urlopen(request, timeout=60) as response:
            blob = response.read()
        if blob.startswith(b"\x1f\x8b"):
            blob = gzip.decompress(blob)
        verify(blob, RAW_SHA256, "Download")
        DATA.mkdir(parents=True, exist_ok=True)
        save_or_verify(path, blob)
    else:
        raise FileNotFoundError(f"{path}. Run again with --download to retrieve OpenML v1.")
    verify(blob, RAW_SHA256, "OpenML v1")
    return blob


def annual_policy_groups(blob, annual_output=None):
    source = io.StringIO(blob.decode("utf-8-sig"), newline="")
    columns = []
    for line in source:
        line = line.strip()
        if line.lower().startswith("@attribute "):
            columns.append(line.split()[1].strip("'\u0022"))
        if line.lower() == "@data":
            break
    normalized_columns = [column.lower() for column in columns]
    id_col, exposure_col, claims_col = (
        normalized_columns.index(key) for key in ("idpol", "exposure", "claimnb")
    )
    annual_writer = None
    if annual_output is not None:
        annual_writer = csv.writer(annual_output, lineterminator="\n")
        annual_writer.writerow(columns)
    groups = [[], []]
    for row in csv.reader(source, quotechar="'"):
        if row and not row[0].startswith("%") and float(row[exposure_col]) == 1:
            claim = int(float(row[claims_col]) > 0)
            groups[claim].append(int(float(row[id_col])))
            if annual_writer is not None:
                annual_writer.writerow(row)
    if tuple(map(len, groups)) != (156914, 11211):
        raise ValueError("Unexpected annual policy counts")
    if len(set(groups[0] + groups[1])) != 168125:
        raise ValueError("Duplicate annual policy ID")
    return groups


def sorted_groups(groups, scope):
    def sort_key(policy_id):
        payload = f"{scope}:{policy_id}".encode("ascii")
        return hashlib.sha256(payload).digest(), policy_id

    return [sorted(group, key=sort_key) for group in groups]


def choose(groups, start, stop, positive_start, positive_stop):
    negative, positive = groups
    return sorted(
        negative[start - positive_start : stop - positive_stop]
        + positive[positive_start:positive_stop]
    )


def make_manifest(groups):
    test = choose(sorted_groups(groups, "test-20261203"), 0, 10000, 0, 667)
    test_ids = set(test)
    pool = [[policy_id for policy_id in group if policy_id not in test_ids] for group in groups]

    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("seed", "role", "min_calibration_size", "IDpol"))
    writer.writerows(("", "test", "", policy_id) for policy_id in test)
    for seed in SEEDS:
        run = sorted_groups(pool, f"run-{seed}")
        train = choose(run, 0, 3000, 0, 200)
        writer.writerows((seed, "train", "", policy_id) for policy_id in train)
        start, positive_start = 3000, 200
        for size, positives in CALIBRATION:
            stop, positive_stop = 3000 + size, 200 + positives
            block = choose(run, start, stop, positive_start, positive_stop)
            writer.writerows((seed, "calibration", size, policy_id) for policy_id in block)
            start, positive_start = stop, positive_stop
    return output.getvalue().encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch the source if missing.")
    parser.add_argument(
        "--export-annual",
        action="store_true",
        help="Export the annual policy rows to data/freMTPL2freq_annual.csv.",
    )
    args = parser.parse_args()
    annual_output = io.StringIO(newline="") if args.export_annual else None
    groups = annual_policy_groups(read_source(args.download), annual_output)
    manifest = make_manifest(groups)
    digest = verify(manifest, SPLIT_SHA256, "Split manifest")
    save_or_verify(DATA / "split_ids.csv", manifest)
    if annual_output is not None:
        annual_path = DATA / "freMTPL2freq_annual.csv"
        annual_csv = annual_output.getvalue().encode("utf-8")
        save_or_verify(annual_path, annual_csv)
        print(f"{annual_path.name} SHA-256: {hashlib.sha256(annual_csv).hexdigest()}")
    print(f"Annual policies: {sum(map(len, groups)):,}; positive cases: {len(groups[1]):,}")
    print(f"Split manifest SHA-256: {digest}")


if __name__ == "__main__":
    main()
