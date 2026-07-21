# Optional PyRadiomics comparator installation

## Why it is separated from the main environment

The main repository workflow (B1--B4 training, PET-to-CONCH preprocessing, PET-only hotspot visualisation, tumour-versus-normal localisation, deletion faithfulness and H&E concordance) does not require PyRadiomics. PyRadiomics is used only for the optional PET-radiomics retrieval baseline.

On modern Python/pip combinations, `pip install pyradiomics` may download a source distribution and fail inside pip build isolation because its build step imports NumPy before NumPy is available in the isolated build environment. The main package therefore does not install PyRadiomics automatically.

## Recommended main environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e '.[dev,medical-images]'
pytest -q
```

This is sufficient for B1, B2, B3, B4a, B4b and all hotspot validations except the optional radiomics comparator.

## Option A: separate Python 3.10 radiomics environment

Run this only when generating `PET_radiomics.npz` files:

```bash
python3.10 -m venv .venv-radiomics
source .venv-radiomics/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install 'numpy==1.26.4' 'pandas>=2.0,<3' 'scipy>=1.10,<2' 'PyYAML>=6.0' 'SimpleITK>=2.3'
python -m pip install --no-build-isolation 'pyradiomics==3.0.1'
python -c "import radiomics; print(radiomics.__version__)"
```

Then run the fold-specific radiomics commands from the real-data runbook. Keep B4/CONCH processing in the main `.venv`; only the generated radiomics NPZ files are exchanged between environments.

## Option B: official PyRadiomics distribution routes

When local source compilation remains problematic, use an official binary/distribution route from PyRadiomics: Conda (`conda install -c radiomics pyradiomics`) or its documented Docker CLI image. Record the exact installation route and PyRadiomics settings used for manuscript reproduction.

## Immediate recovery from the failed installation log

From the repository directory in your existing `.venv`, do not rerun the failing extra from the unpatched package. Either download the patched archive, or run:

```bash
python -m pip install -e '.[dev]'
python -m pip install nibabel SimpleITK torchvision
pytest -q
```

This installs the complete B4/hotspot workflow without the optional PyRadiomics comparator.
