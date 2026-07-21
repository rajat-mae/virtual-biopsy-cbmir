# Plot original PET values for SOG591 using PET JSON tile coordinates (v0.7.8)

This update keeps the lesion support defined by the PET embedding JSON coordinate grid and samples original PET values from the local PET image `Non_Masked_Zero_591`.

It also resolves the patient-ID mismatch automatically or explicitly:
- hotspot-label patient ID: `SOG591`
- local PET/JSON source ID: `591`

The resulting figure uses:
- PET JSON coordinates for the displayed tile grid;
- original PET values sampled at those tile coordinates for the PET panel;
- saved B1/B2/B3 inferred phenotype labels for the hotspot overlays.
