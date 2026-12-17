"""
sample_description.py
=====================
Sex, maternal education and household income of the analyzed sample, by
visit (Methods 2.1, Supplementary Results R1).

Maternal education (highest level attended, 7 categories) and gross monthly household
income (5 bands) are the YOUth demographic questionnaire scores for each
visit: education reported during pregnancy and updated at 10m and 3y when a
change was reported; income reported at each visit, derived from the annual
band when the monthly amount could not be estimated, and carried forward
from the most recent earlier report when missing. Education is grouped as
low (primary, pre-vocational secondary), middle (senior general secondary,
pre-university, secondary vocational) and high (higher professional,
university). Percentages are of children with data.

Inputs:  PREPROC_ROOT/00_inputs/demographics_mother_all_timepoints.csv
         PREPROC_ROOT/00_inputs/demo_info_clean.csv (mother-child link)
         OUTPUT_ROOT/analysis/youth_ms_analysis_long.csv
Output:  OUTPUT_ROOT/analysis/sample_description.csv

Usage:  python sample_description.py
"""

import os

import pandas as pd

from config import OUTPUT_ROOT, PREPROC_ROOT, TIMEPOINTS

INPUTS = os.path.join(PREPROC_ROOT, "00_inputs")
EDU_GROUPS = ([0, 2, 5, 7], ["low", "middle", "high"])
INCOME_GROUPS = ([0, 2, 3, 4, 5], ["< 2000", "2000-3000", "3000-4000", "> 4000"])


def main():
    long = pd.read_csv(os.path.join(OUTPUT_ROOT, "analysis", "youth_ms_analysis_long.csv"),
                       usecols=["base_id", "timepoint", "age_months", "sex"])
    visits = long.drop_duplicates(["base_id", "timepoint"])
    link = pd.read_csv(os.path.join(INPUTS, "demo_info_clean.csv"))[["mother_id", "child_id"]].drop_duplicates()
    demo = pd.read_csv(os.path.join(INPUTS, "demographics_mother_all_timepoints.csv"))
    X = (visits.merge(link, left_on="base_id", right_on="child_id", how="left")
               .merge(demo, left_on="mother_id", right_on="SubjectNo", how="left"))
    assert len(X) == len(visits), "a child is linked to more than one mother"

    children = visits.drop_duplicates("base_id")
    rows = [{"visit": "all", "variable": "children", "level": "", "n": len(children), "pct": 100.0},
            {"visit": "all", "variable": "sex", "level": "female", "n": int((children.sex == "female").sum()),
             "pct": 100 * (children.sex == "female").mean()}]
    for tp in TIMEPOINTS:
        x = X[X.timepoint == tp]
        rows.append({"visit": tp, "variable": "child-visits", "level": "", "n": len(x), "pct": 100.0})
        rows.append({"visit": tp, "variable": "sex", "level": "female", "n": int((x.sex == "female").sum()),
                     "pct": 100 * (x.sex == "female").mean()})
        for var, col, (bins, labels) in (("maternal education", f"edu_final_mother_{tp}", EDU_GROUPS),
                                         ("household income (EUR/month)", f"income_final_mother_{tp}", INCOME_GROUPS)):
            g = pd.cut(x[col], bins, labels=labels)
            counts = g.value_counts().reindex(labels)
            for level, n in counts.items():
                rows.append({"visit": tp, "variable": var, "level": level, "n": int(n), "pct": 100 * n / counts.sum()})
            rows.append({"visit": tp, "variable": var, "level": "missing", "n": int(g.isna().sum()), "pct": float("nan")})

    out = pd.DataFrame(rows)
    out["pct"] = out.pct.round(1)
    path = os.path.join(OUTPUT_ROOT, "analysis", "sample_description.csv")
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print("\nSaved", path)


if __name__ == "__main__":
    main()
