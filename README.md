# ELEN0062 Project 3: vessel type classification

Louis Bollinne, Evan Jeanpierre

## Setup

```
pip install -r requirements.txt
```

Extract the files of `data.zip` (projects website) into a folder `Data/` next to the scripts:
`train_tracks.csv`, `train_static.csv`, `train_labels.csv`, `test_tracks.csv`, `test_static.csv`.
Another folder can be given as first argument of each script, e.g. `python qda.py path/to/Data`.

## Scripts

Each script prints its cross-validation results. All of them use the same five folds grouped by vessel and fixed random seeds, so the results are reproducible.

| Command | Output | Time |
|---|---|---|
| `python baseline.py` | results of the 1-NN of the starter code | a few seconds |
| `python qda.py` | `submission_qda.csv` | about 1 min |
| `python decision_tree.py` | `submission_tree.csv` | about 1 min |
| `python gradient_boosting.py` | `submissionGB.csv` (final submission) | about 4 min |
| `python cnn_1d.py` | `submission_cnn.csv` | about 1 min |
| `python analysis.py` | figures in `report/` and the numbers of the report | about 8 min |

`starter_code.py` is the starter code of the statement. `baseline.py` and the other scripts import some of its functions or those of `gradient_boosting.py`, so all the files must stay in the same folder.

## Report

`report/report.tex` (compiled: `report/report.pdf`).
