import sys
import os
import argparse

import pandas as pd
import numpy as np
import msprime

# ----------------------------
# ARGUMENT PARSING
# ----------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "-region",
    required=True,
    type=int,
    help="Chromosome/region number"
)

parser.add_argument(
    "-num_replicates",
    required=True,
    type=int,
    help="Number of simulation replicates"
)

parser.add_argument(
    "-mut_map",
    required=True,
    type=str,
    help="Mutation rate map file"
)

parser.add_argument(
    "-rec_map",
    required=True,
    type=str,
    help="Recombination rate map file"
)

args = parser.parse_args()

region = args.region
num_replicates = args.num_replicates
mut_map_file = args.mut_map
rec_map_file = args.rec_map

# ----------------------------
# VERIFY INPUT FILES
# ----------------------------

if not os.path.exists(mut_map_file):
    raise FileNotFoundError(
        f"Mutation map not found: {mut_map_file}"
    )

if not os.path.exists(rec_map_file):
    raise FileNotFoundError(
        f"Recombination map not found: {rec_map_file}"
    )

# ----------------------------
# CHROMOSOME LENGTHS
# ----------------------------

chroms = {
    1: 41753676,
    2: 48761417,
    3: 43688107,
    4: 43005059,
    5: 52258878,
    6: 47563425,
    7: 35407775,
    8: 37683605,
    9: 31507273,
    10: 16668489,
    11: 25766378,
    12: 32949379,
    13: 26613310,
    14: 25869161,
    15: 25264277,
    16: 10601794,
    17: 29059995,
    18: 20830232,
    19: 3135291,
    20: 15401882
}

if region not in chroms:
    raise ValueError(
        f"Region {region} not found in chromosome dictionary"
    )

seq_len = chroms[region]

# ----------------------------
# LOAD MAPS
# ----------------------------

mut_rates = np.loadtxt(mut_map_file)
rec_rates = np.loadtxt(rec_map_file)

if len(mut_rates) != len(rec_rates):
    raise ValueError(
        "Mutation and recombination maps must contain "
        "the same number of intervals"
    )

window_size = 1000

expected_windows = int(
    np.ceil(seq_len / window_size)
)

if len(mut_rates) != expected_windows:
    raise ValueError(
        f"Mutation map has {len(mut_rates)} windows "
        f"but chromosome {region} requires "
        f"{expected_windows}"
    )

if len(rec_rates) != expected_windows:
    raise ValueError(
        f"Recombination map has {len(rec_rates)} windows "
        f"but chromosome {region} requires "
        f"{expected_windows}"
    )

# ----------------------------
# BUILD RATEMAPS
# ----------------------------

positions = np.arange(
    0,
    expected_windows * window_size + 1,
    window_size
)

# make final interval end exactly at chromosome length
positions[-1] = seq_len

mut_rate_map = msprime.RateMap(
    position=positions,
    rate=mut_rates
)

rec_rate_map = msprime.RateMap(
    position=positions,
    rate=rec_rates
)

print(f"Chromosome: {region}")
print(f"Chromosome length: {seq_len:,}")
print(f"Mutation map: {mut_map_file}")
print(f"Recombination map: {rec_map_file}")
print(f"Intervals loaded: {len(mut_rates):,}")

# ----------------------------
# DEMOGRAPHY + SIMULATION
# ----------------------------

def rhesus_demog(
    num_replicates,
    mut_rate_map,
    rec_rate_map,
    seq_len
):

    N = 64722.5

    t_bot = 139371
    N_target_bot = 76024.5
    N_other_bot = 270071.5

    t_bot_2 = 71781
    N_target_bot_2 = 219782.5
    N_other_bot_2 = 270071.5

    t_bot_3 = 8814
    N_target_bot_3 = 219782.5
    N_other_bot_3 = 14091

    demography = msprime.Demography()

    demography.add_population(
        name="rhesus_chin",
        description="Chinese rhesus population",
        initial_size=N_target_bot_3,
        growth_rate=0,
        default_sampling_time=0,
        initially_active=True,
    )

    demography.add_population(
        name="rhesus_indi",
        description="Indian rhesus population",
        initial_size=N_other_bot_3,
        growth_rate=0,
        default_sampling_time=0,
        initially_active=True,
    )

    demography.add_population(
        name="rhesus_anc",
        description="Ancestral population",
        initial_size=N,
        growth_rate=0,
        default_sampling_time=0,
        initially_active=False,
    )

    demography.add_population_parameters_change(
        time=t_bot_3,
        population="rhesus_indi",
        initial_size=N_other_bot_2
    )

    demography.add_population_parameters_change(
        time=t_bot_2,
        population="rhesus_chin",
        initial_size=N_target_bot
    )

    demography.add_population_split(
        time=t_bot,
        derived=["rhesus_chin", "rhesus_indi"],
        ancestral="rhesus_anc"
    )

    demography.set_migration_rate(
        "rhesus_chin",
        "rhesus_indi",
        rate=6.63e-06
    )

    demography.set_migration_rate(
        "rhesus_indi",
        "rhesus_chin",
        rate=1.46e-05
    )

    demography.sort_events()

    for rep in range(num_replicates):

        ts = msprime.sim_ancestry(
            samples={"rhesus_chin": 20},
            demography=demography,
            recombination_rate=rec_rate_map,
            sequence_length=seq_len
        )

        ts = msprime.sim_mutations(
            ts,
            rate=mut_rate_map
        )

        yield rep, ts

# ----------------------------
# OUTPUT DIRECTORY
# ----------------------------

output_dir = (
    "/path/to/folder"
)

os.makedirs(output_dir, exist_ok=True)

# ----------------------------
# RUN SIMULATIONS
# ----------------------------

for rep, ts in rhesus_demog(
    num_replicates,
    mut_rate_map,
    rec_rate_map,
    seq_len
):

    lst = []

    for var in ts.variants():

        unique, counts = np.unique(
            var.genotypes,
            return_counts=True
        )

        if len(counts) > 1:
            mac = counts.min()
        else:
            mac = 0

        # keep only segregating sites
        if mac == 0:
            continue

        lst.append([
            int(var.site.position),
            mac
        ])

    df = pd.DataFrame(
        lst,
        columns=["position", "x"]
    )

    df["n"] = 20
    df["folded"] = 1

    df = df[
        df["x"] < 20
    ]

    df2 = pd.DataFrame(
        lst,
        columns=["physPos", "x"]
    )

    df2["n"] = 20
    df2["genPos"] = "NA"

    df2 = df2[
        ["physPos", "genPos", "x", "n"]
    ]

    df2 = df2[
        df2["x"] < 20
    ]

    spectrum_file = os.path.join(
        output_dir,
        f"chinese_region{region}_rep{rep}_SF2.aff"
    )

    scan_file = os.path.join(
        output_dir,
        f"chinese_region{region}_rep{rep}_BM.aff"
    )

    df.to_csv(
        spectrum_file,
        sep="\t",
        index=False
    )

    df2.to_csv(
        scan_file,
        sep="\t",
        index=False
    )

    print(
        f"Finished replicate "
        f"{rep + 1}/{num_replicates}"
    )