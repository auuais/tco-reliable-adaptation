# Fresh sites for effective LoRA averaging

The intake picked the first two eligible sites from ARKitScenes Validation and Hypersim Test by ascending publisher identifiers. ARKitScenes visits were grouped by published site identifiers and shared registered laser scans. Hypersim excluded every previously encountered scene prefix and selected distinct prefixes. Within each site, the existing five-view intake used timestamp and pose matching for ARKitScenes and the first eligible fixed-stride window for Hypersim. It checked publisher member availability, calibration and unique RGB hashes before sealing each window. The Hypersim Test scene ai_015_010 had a nonrigid source camera and failed the pose check before any reference values were opened.

| Dataset | Publisher source | Site group | Five source frames or millisecond timestamps |
| --- | --- | --- | --- |
| ARKitScenes Validation | 382851 / 41254432 | 382851 | 96416333, 96416517, 96416717, 96416916, 96417116 |
| ARKitScenes Validation | 382854 / 41254400 | 382854 | 95667795, 95668595, 95669395, 95670194, 95670994 |
| Hypersim Test | ai_014_006 / cam_00 | ai_014 | 1, 5, 9, 13, 17 |
| Hypersim Test | ai_018_001 / cam_00 | ai_018 | 5, 6, 7, 8, 9 |

The pre-intake working-tree and private archive sweep checked manifests, results, docs, reports, run logs, archived results, and top-level project notes. It identified 138 prior ARKitScenes visits and 11 Hypersim labels in 2,097 records, including transfer attempts and loader qualifications. It excluded byte-identical publisher catalogues and a historical summary derived entirely from such catalogues. An exact-identifier Git history search across all refs returned only that historical summary. None of the chosen site groups overlap the recorded prior site groups. Freshness here refers to recorded project exposure and publisher groupings. [Original exposure sweep digest](../tco_six120_v1/public/predecessor_registrations.json) · [History check](fresh_packet_verification.json)

Model packets contain five RGB images with extrinsics and intrinsics. A separate file for each site contains the surface points and valid mask. Both packet types have recorded SHA-256 file and array digests. The packet checks confirmed array shapes and dtypes, finite tensors, RGB in [0, 1], nonempty reference support in each view, and zero values outside the reference mask. [Original window-lock digests](../tco_six120_v1/public/predecessor_registrations.json) · [Combined roster](fresh_packets.json)
