# stDGRN Benchmark Datasets

All preprocessed real and simulated spatial transcriptomics datasets analyzed in the paper are hosted on Zenodo:

- **Zenodo DOI**: https://doi.org/10.5281/zenodo.24913100
- **Record URL**: https://zenodo.org/records/24913100

## Download and Setup

Download `Real.zip` (943 MB, 60 real benchmark settings) and `Sim.zip` (1.12 GB, 56 simulated benchmark settings) from Zenodo, and extract both archives directly into this `Datasets/` directory:

```bash
unzip Real.zip -d ./Datasets/
unzip Sim.zip -d ./Datasets/
```

## Expected Directory Structure

```text
Datasets/
├── Real/
│   ├── TFs+500/
│   │   ├── Non-Specific/
│   │   │   └── Dataset1 ... Dataset15/
│   │   └── STRING/
│   │       └── Dataset1 ... Dataset15/
│   └── TFs+1000/
│       ├── Non-Specific/
│       │   └── Dataset1 ... Dataset15/
│       └── STRING/
│           └── Dataset1 ... Dataset15/
└── Sim/
    ├── TFs+500/
    │   ├── cells500/
    │   │   └── SIM500_{hESC,hHEP,mDC,mESC,mHSC-E,mHSC-GM,mHSC-L}/
    │   ├── cells1000/
    │   ├── cells2000/
    │   └── cells5000/
    └── TFs+1000/
        ├── cells500/
        ├── cells1000/
        ├── cells2000/
        └── cells5000/
```



See the root [README.md](../README.md) for usage, training, and evaluation commands.
