import allel
import numpy as np
import pandas as pd
import os

# ----------------------------
# USER SETTINGS
# ----------------------------

vcf_file = "/path/to/vcf/rhesus.vcf"

output_file = "/path/to/output/all_exon_summaries.txt"

# interval file: exon chr start end accessible_sites
interval_file = "/path/to/exon/coordinates/exons.txt"

# ----------------------------
# READ EXON INTERVALS
# ----------------------------

interval_df = pd.read_csv(
    interval_file,
    sep="\t",
    header=None,
    names=["exon", "chr", "start", "end", "accessible_sites"],
    dtype={"chr": str}
)

# ----------------------------
# READ VCF ONCE
# ----------------------------

print("Reading VCF...")

callset = allel.read_vcf(
    vcf_file,
    fields=["variants/CHROM",
            "variants/POS",
            "calldata/GT"]
)

chroms = callset["variants/CHROM"]
pos = callset["variants/POS"]
gt = allel.GenotypeArray(callset["calldata/GT"])

print(f"Loaded {len(pos):,} variants")

# Number of chromosomes
n_chrom = gt.n_samples * 2

# Watterson constant
a1 = np.sum(1.0 / np.arange(1, n_chrom))

# ----------------------------
# PROCESS EXONS
# ----------------------------

results = []

for idx, row in interval_df.iterrows():

    exon = row["exon"]
    chrom = row["chr"]
    start = int(row["start"])
    end = int(row["end"])
    accessible_sites = int(row["accessible_sites"])

    if idx % 100 == 0:
        print(f"Processing exon {idx+1}/{len(interval_df)}")

    # variants within exon
    mask = (
        (chroms == chrom) &
        (pos >= start) &
        (pos <= end)
    )

    if not np.any(mask):

        results.append({
            "exon": exon,
            "chr": chrom,
            "start": start,
            "end": end,
            "tajimas_d": np.nan,
            "watterson_theta": 0,
            "segregating_sites": 0,
            "singletons": 0,
            "total_sites_used": 0
        })

        continue

    exon_gt = gt[mask]

    ac = exon_gt.count_alleles()

    seg_mask = ac.is_segregating()

    ac = ac[seg_mask]

    S = len(ac)

    if S == 0:

        results.append({
            "exon": exon,
            "chr": chrom,
            "start": start,
            "end": end,
            "tajimas_d": np.nan,
            "watterson_theta": 0,
            "segregating_sites": 0,
            "singletons": 0,
            "total_sites_used": 0
        })

        continue

    # singletons
    is_singleton = np.any(ac == 1, axis=1)
    n_singletons = int(is_singleton.sum())

    # Watterson's theta
    if accessible_sites > 0:
        theta_w = S / (a1 * accessible_sites)
    else:
        theta_w = 0

    # Tajima's D
    try:
        tajima_d = allel.tajima_d(ac)
    except Exception:
        tajima_d = np.nan

    results.append({
        "exon": exon,
        "chr": chrom,
        "start": start,
        "end": end,
        "tajimas_d": tajima_d,
        "watterson_theta": theta_w,
        "segregating_sites": S,
        "singletons": n_singletons,
        "total_sites_used": S
    })

# ----------------------------
# WRITE OUTPUT
# ----------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    output_file,
    sep="\t",
    index=False
)

print(f"Finished. Results written to:\n{output_file}")