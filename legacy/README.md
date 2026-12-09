# Legacy pipeline (NEUROVASC only)

The training pipeline of the first submission, kept unchanged for the NEUROVASC results
(Suppl. Table S17): `RGCNNet`, preprocessing of the MEDS-RDF graph into `processed_data/`, and
stratified 10-fold cross-validation (`random_state=77`) over the graph nodes.

It is used only through `experiments/neurovasc_seeded.py`. That script puts this folder on
`sys.path`, so the modules are imported under their original names (`configs`, `models`,
`pipelines`, `utils`, `generation`). The MIMIC-IV experiments use `pcgnn/` instead.
