"""Audit all city names and all undirected road-route pairs in Exercise 3.

Run from project root:
    uv run python tools/check_routes.py
"""
from pathlib import Path
import sys

from bio_inspired_optimisation.tsp_data import (
    audit_route_names,
    build_tsp_from_zip,
    load_local_routes,
)

ROOT = Path(__file__).resolve().parents[1]
blob, location = load_local_routes(ROOT)
if blob is None:
    print("No official routes found in data/routes/ or data/routes.zip")
    sys.exit(1)

print(f"Source: {location}")
report = audit_route_names(blob)
print(f"City names:       {report['cities']}")
print(f"Possible pairs:   {report['expected_pairs']}")
print(f"Route files:      {report['route_files']}")
print(f"Matched pairs:    {report['matched_pairs']}")
print(f"Summary entries:  {report['summary_entries'] if report['summary_entries'] is not None else 'not included'}")

for field in ('missing_pairs', 'unused_route_files', 'broken_summary_links'):
    if report[field]:
        print(f"\n{field} ({len(report[field])}):")
        for value in report[field]:
            print('  -', value)

complete = (
    not report['missing_pairs']
    and not report['unused_route_files']
    and not report['broken_summary_links']
    and report['route_files'] == report['expected_pairs']
    and (report['summary_entries'] is None
         or report['summary_entries'] == report['expected_pairs'])
)
if not complete:
    print("\nERROR: Dataset names or city pairs are incomplete or inconsistent.")
    sys.exit(1)

print("\nChecking all route geometries and distances...")
all_data = build_tsp_from_zip(blob, report['city_names'])
assert len(all_data.shapes) == report['expected_pairs']
assert (all_data.distances >= 0).all()
assert (all_data.distances.T == all_data.distances).all()
print("OK: Every pair resolves, and all route geometries load successfully.")
