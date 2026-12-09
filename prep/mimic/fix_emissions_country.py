"""Recompute CodeCarbon emissions of the tabular baselines with the Italian grid intensity.

CodeCarbon geolocates the host by IP; on this machine the lookup alternated between ITA and CAN
(0.004 kg/kWh), so some folds reported emissions about 80x too low. Energy (kWh) does not depend
on the location, so emissions = energy x ITA intensity (taken from the folds attributed to ITA).
Writes emissions_ita.csv and costs_per_fold_ita.csv next to the originals, and
<exp>/emissions_ita_summary.csv. The RGCN runs set the country explicitly (pcgnn CostConfig).

    python prep/mimic/fix_emissions_country.py exp-1k exp-1k-0.9
"""

import glob
import sys

import pandas as pd

from paths import enter_data_root


def main(exps):
    files = [f for e in exps for f in sorted(glob.glob(f"{e}/*/meds/*/metrics_*/emissions.csv"))]
    allrows = pd.concat([pd.read_csv(f) for f in files])
    ita = allrows[allrows.country_iso_code == "ITA"]
    k = (ita.emissions / ita.energy_consumed).median()
    print(f"ITA intensity from {len(ita)} folds: {k:.6f} kg/kWh "
          f"(range {(ita.emissions / ita.energy_consumed).min():.6f}-{(ita.emissions / ita.energy_consumed).max():.6f})")

    for exp in exps:
        summary = []
        for f in sorted(glob.glob(f"{exp}/*/meds/*/metrics_*/emissions.csv")):
            d = pd.read_csv(f)
            n_wrong = int((d.country_iso_code != "ITA").sum())
            d["emissions_original"] = d.emissions
            d["country_original"] = d.country_iso_code
            d["emissions"] = d.energy_consumed * k
            d["emissions_rate"] = d.emissions / d.duration
            d["country_iso_code"], d["country_name"] = "ITA", "Italy"
            d.to_csv(f.replace("emissions.csv", "emissions_ita.csv"), index=False)

            c = f.replace("emissions.csv", "costs_per_fold.csv")
            try:
                cp = pd.read_csv(c)
                cp["emissions_kg_original"] = cp.emissions_kg
                # match on CodeCarbon's project_name "<model>_fold_<k>"
                key = cp.model + "_fold_" + cp.fold.astype(str)
                by_name = d.drop_duplicates("project_name", keep="last").set_index("project_name").emissions
                if key.isin(by_name.index).all():
                    cp["emissions_kg"] = key.map(by_name).values
                    cp.to_csv(c.replace("costs_per_fold.csv", "costs_per_fold_ita.csv"), index=False)
                else:
                    print(f"  {c}: cost rows do not match emissions rows; costs_per_fold_ita.csv not written")
            except FileNotFoundError:
                pass

            parts = f.split("/")
            summary.append({"task": parts[1], "subsample": parts[3], "folds": len(d), "folds_not_ITA": n_wrong,
                            "kwh_mean": d.energy_consumed.mean(), "kg_original_mean": d.emissions_original.mean(),
                            "kg_ita_mean": d.emissions.mean()})
        s = pd.DataFrame(summary)
        s.to_csv(f"{exp}/emissions_ita_summary.csv", index=False)
        print(f"{exp}: {len(s)} runs, {int((s.folds_not_ITA > 0).sum())} with folds attributed to another country")


if __name__ == "__main__":
    enter_data_root()
    main(sys.argv[1:] or ["exp-1k", "exp-1k-0.9"])
