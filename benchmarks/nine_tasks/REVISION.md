# From a preview to a zoom decision

The revision asks whether training an explicit view choice helps at a fixed budget. All code here operates on local data. It has no microscope client or answer endpoint.

## Reproduce

Use the same dependencies and working directory convention as the original nine-task benchmark. In a clean directory copy the original weights and captures from the first evidence archive and checkpoints from the revision archive. Set CODE to the absolute path of this directory in the clone, then run the commands below from the data directory.

```bash
python "$CODE/reproduce.py" --sandbox-crops
python "$CODE/run_revision.py"
python "$CODE/particle_policy.py" /absolute/path/to/revision/captures
```

To train new policies, omit the checkpoints directory and add --fit to the second command. Use --train with the first command to rebuild the original networks. Omit --sandbox-crops for generated tests only. The replay uses the separate new scans. It stops if an action requests a different field from the one recorded. Model rounding and timing may depend on hardware.

## Methods

The old JEPA ranked fields independently using a frozen representation. The revision trains a task-conditioned choice among four fields, with one positive and three negatives from the same family. Each model sees a 48 × 48 preview plus its row and local intensity residuals. The action is a tile index. Two detail views are allowed. The reinspection of a pillar at a second angle costs another scan.

Three matched fits per arm use seeds 17, 29 and 43, each with 900 updates of six four-tile groups. They share initialization, sampling, blur and noise augmentation, a task-specific heatmap head, a ranking loss, a binary presence loss, a localization loss and a variance hinge. The three arms isolate different changes.

* Direct uses only the supervised preview objectives and the variance hinge.
* Intent adds prediction of the frozen original JEPA teacher's high-resolution representation and trains the same action head on the predicted and observed representations. The observed branch is used only in training.
* Intent + SADL adds a one-sided supply penalty with coefficient 0.06. The excitation and transmission capacities use the finite-batch formulas in equations 2–9 of Sun et al. We use four pooled spatial locations per field, a variance-hinge demand rather than SIGReg, gamma 9 and relative ridge 0.001. The endpoint used by the supply penalty is detached. Effective rank uses the entropy of normalized singular values after centering pooled feature vectors across fresh images.

This is an SEM adaptation of the shared action operator in [INTACT](https://arxiv.org/abs/2607.26056) and the encoder constraint in [SADL](https://arxiv.org/abs/2611.21596). Location labels and synthetic masks supply supervision. There is no continuous robot control, unknown-goal planning or autonomous column alignment.

## Evaluation

Fresh and rough use distinct seeds beginning at 910001 and 920001, with an offset of 1000 per family, 80 standard and 64 noisy scenes per family. Test and stress replay the original seeds. The independent blank maximum cutoff uses the 61st ordered score of 64 null calibration scenes. Old and new predictions only access the selected tiles for the final decision. The original JEPA, pretrained guide and three new approaches share the original pretrained U-Net detail detector. U-Net guide uses the original plain U-Net throughout. A pretrained guide is included to hold the detail detector fixed when comparing the guides.

The conservative check also requires the selected detail tile to exceed the existing classical cutoff calibrated on four-tile blank maxima. It can reject a true target. The original matched controls reuse background images and are descriptive. All reported pass rates include missing estimates and suppressed alarms as failures on positive scenes. The paired intervals resample scenes within family 4,000 times and keep the two particle outcomes together.

Results are in results/revised.csv, by_task.csv, intervals.csv and, when applicable, paired_controls.csv. A slash followed by a seed denotes a single preview policy, still using the common ensemble for detail. Physical tolerances follow the original benchmark. The viewer uses preview images, while numerical decisions use the original arrays. The tests check leakage across split seeds, both previous baselines, score gates, gradient routing and geometric consistency.

## Separate particle replay

On a level 100× full frame the particle procedure first proposes bright rings with interior contrast, then reweights each proposal using the seed-17 SADL model. It inspects the best region at 1,700× and uses the first fitted center to request a 2,220× confirmation. A single survey is enough. Two passing rim fits must agree within 2 µm in center and 4% in diameter. A close runner-up warrants inspection because multiple different particles can be repeatable. Agreement does not identify a designated target. This is separate from the fixed-grid two-view benchmark.

The extra one-zoom analysis recalibrates the detector threshold with only the top-ranked view on each of the original blank calibration scenes. It writes results/one_zoom.csv. This ablation is exploratory. A smaller acquisition count does not establish the wall time of a new online policy.
