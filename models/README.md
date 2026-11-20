# Trained `FullResDilatedCNN` Checkpoints

Contains all **27** final trained PyTorch checkpoints across the 9 evaluated input tile widths (`1x1` to `81x81` pixels, `0.15 m` to `12.15 m` at `0.15 m/pixel`) and 3 random training seeds (`0, 1, 2`), trained with self-anchored `L1` loss (`50/50` shade/open sampling) under `code/dnn_model/trainer.py`.

Every checkpoint shares the identical architecture (`FullResDilatedCNN`, **55,729** trainable parameters).
