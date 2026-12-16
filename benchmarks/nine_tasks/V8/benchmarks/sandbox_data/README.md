# Sandbox SEM image collection and annotation

The December 15 collection contains 42 fresh 1024 × 768 images from the official virtual SEM. All were acquired in unscored sandbox sessions. The image source is a digital twin. No defects, noise or image content were added locally. The nine inspection tasks are indexed by the structure a search would inspect. The sandbox did not provide fault labels.

## Inspect the data

Open SEM_Crop_Browser.html in a browser to trace a region to its source frame and read the annotation. SEM_Annotation_Guide.pdf provides the index and a complete contact sheet. Both are also provided as separate files. The separate archive supplement is excluded from this collection and from model fitting.

- frames/ contains raw detector PNGs and readouts. frames.csv includes stage position in µm, tilt, field width, working distance, sampling and time. records/plan.json lists the actual order. records/events.jsonl contains instrument operation timings and response codes.
- regions.jsonl preserves the 79 reviewed regions, including full-frame polygons. The label files in particle/, layout/ and lens.json document the review decisions. particle/truncated.json flags incomplete objects. Unmarked pixels are unknown.
- crops/ contains 457 native, unscaled regions. crops.csv is the index. crops.jsonl includes polygon vertices. The nine tables in tasks/ can refer to the same crop. For example, tasks 4 and 5 both inspect the spaces between conductive tracks and the tracks themselves. Never add the nine counts to estimate independent sample size.
- masks/ contains only the 11 close-ups with usable outlines. Nonzero pixels mark the visible particle. The size is the diameter of an equal-area circle calculated from the projected outline. Use the diameter_um field in crops.jsonl. Apparent survey sizes in the annotation diagnostics are excluded from this target.
- pillar_tops/ contains 1,034 patches centered on image intensity peaks from four frames. pillar_tops.csv gives the source box and point for each. See records/peak_review.jpg for the overlays. They are correlated observations of periodic features. Missing sites, sidewall slopes and pillar identities cannot be inferred from these labels.
- particle_pilot/ contains the small U-Net, configuration, output masks and per-image agreement with the reviewed annotations. Only three close-ups trained the model. Eight different-seed close-ups were used for validation. No official score or end-to-end search result was obtained.

## Training conventions

The use column separates measure (11 usable masks), location (16 position-only objects), context (352 windows of a recognizable structure) and review (78 ambiguous windows). Use measure and location for particle location only where labels are present. Exclude review. Use context for representation learning or structure recognition. Neither context nor an unmarked area supplies a negative fault label. The projected coordinates are zero-based, with x to the right, y down, and exclusive right and bottom bounds. Pixel boxes and polygon vertices use the native frame. The object_box_in_crop field uses the crop origin.

Use the assigned split. 156 regions are for training, 182 for validation, 41 for reference, and 78 for review. Group all views derived from one specimen and seed, including recentered tilts. Seed 41 is reserved for reference. Different seeds may share layouts. There is no independent test cohort. The pilot uses an 88 × 88 block average of a fixed centered 704 × 704 field, 120 AdamW steps and no augmentation. Results only measure agreement with the annotations on selected close-ups.

## Optional reproducibility checks

Use Python 3 with Pillow and NumPy. The particle scripts also use SciPy, and the pilot uses PyTorch. From the extracted dataset directory run the following commands. For a repository checkout, substitute the path to benchmarks/sandbox_data for code/sandbox_data. The code never requires an API key for offline work.

```sh
python code/sandbox_data/verify_dataset.py .
python code/sandbox_data/gallery.py . local_browser.html
python code/sandbox_data/particle_pilot.py . train new_pilot
python code/sandbox_data/particle_pilot.py . evaluate new_pilot
```

To regenerate the crops in a working copy, run make_crops.py with the dataset root, then pillar_crops.py with the same root. The region sampler uses seed 462071. The point file is an input. The particle contour scripts use the reviewed selections as inputs. Keep an unmodified original for hash verification.

## Optional sandbox acquisition

The standalone collector is packaged separately from the live session that produced this dataset. It uses the same scan sequence and standard HTTPS transport. Use a fresh output directory and supply the agent key through the SEMTWIN_KEY environment variable. Never include a key in a plan or commit. The plan replays specimen settings and positions. Detector noise, autofocus and session delays can vary.

```sh
python code/sandbox_data/collect_sandbox.py --sandbox records/plan.json new_capture
```

The collector permits the unscored sandbox only. It refuses to take over an unfamiliar session. It does not start a challenge or send answers.
