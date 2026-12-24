# Real CT references

The preprocessing, network and runner tests compare with SynthSeg's own code on crops of
the HCC-TACE-Seg HCC_063 CT at `~/.cache/medmlx/test-data/hcc_063_ct.nii.gz`
(`MEDMLX_TEST_CT` selects another copy). The recordings contain CT voxels, so they stay in
`work/real-reference`, outside Git. `MEDMLX_TEST_REFERENCES` selects another folder. The
tracked fixtures hold only label tables and the seeds of small random networks.

To record them, check out [SynthSeg](https://github.com/BBillot/SynthSeg) at
`2a2aa3bbfccb83f8253a51ca8b329b9938a2646d` and run:

```sh
python scripts/record_preprocessing_reference.py --source PATH_TO_SYNTHSEG
python scripts/record_variant_reference.py --source PATH_TO_SYNTHSEG
```

The first command runs in the project environment. The second needs Python 3.13 with
TensorFlow 2.20.0, TF-Keras 2.20.1, NumPy 2.3.5, SciPy 1.16.2 and NiBabel 5.4.2.
