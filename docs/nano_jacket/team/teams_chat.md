# Teams chat, 16 December (pasted by Yilong); API-key messages left out

| Who | Said | What it means for integration |
|---|---|---|
| Yilong to Adam | Got the repo invitation for "Project 1.10"; an agent may look at it, focus stays on the defect hunt | Side project, out of scope for the merge |
| Jie Fan | Pushed **V3** of the decision module: better image-quality assessment (defocus vs astigmatism vs charging), safeguards against unreliable frames, drift and false verification, action budgeting, server timing, measurement tasks, optional fresh-field focusing against charging. 138 offline tests pass. **Live validation pending.** Next: integrate Mengkun's align-v2.2 and Yilong's RefFreeDetector, for strong astigmatism and charging | Decision agent; offline only |
| Mengkun Tian | Sandbox tests differ a lot from the offline dataset; he changed many strategies after moving from offline data to the sandbox | Prefer sandbox-validated settings over offline-only ones |
| Mengkun Tian | Charging: **Au coating, then a higher voltage on the coated sample**. High voltage should be triggered by Au coating **and** a drop in image sharpness (features hidden by the coating). Points to his earlier conversation with Yilong | Charging recovery rule for asic; not in anyone's code yet (Jie: next version) |
| Mengkun Tian | Testing the 9 practice problems to see realistic issues | Practice results will come from him |
| Jie Fan | V3 has charging and drift detection with a recovery hook; Au coating + higher kV not yet integrated, next version. Asked which tasks charge, which recovery settings work best, action/time costs | Our sandbox findings on asic charging (fresh-field focus walk, detector) answer part of this |
| Mengkun to Yichen | Did you push your object-detection work? | |
| Yichen Yang | Yes, the v8 he had before; runs well offline, **performs badly in actual sandbox tests**; no newer version (usage ran out) | Detector not sandbox-ready |
| Mengkun Tian | The team needs a first reliable version of the detection algorithms so Jie and Yilong can build decisions on their output | Detector output is the interface the decision modules wait for |
| Jie Fan | Do not use V3: at low resolution the server still returns 1024x768 and V3 treated them as small images, so sharpness could be misjudged. **Fixed in V3.1** | Use V3.1 (8c0be51), never V3 (56fccda) |
| Jie Fan | V3.1 submitted; **offline only, no live validation, has not used an API key** | Treat every V3.1 number as offline |

Note: our own check of saved sandbox frames found no 2x2 pixel duplication at 30000x, 1024x768 (lab_scratch/cone_scale/NOTES.md); Jie's 2x2 finding was for low-resolution requests. Both can be true.
