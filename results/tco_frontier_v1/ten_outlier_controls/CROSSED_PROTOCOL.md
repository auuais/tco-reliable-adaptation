# Crossed readouts on two exposed ten-update blocks

Chess seed 117 compares PackedDirect10 with PackedStorage10 because it showed the largest incremental completeness loss in the original three seeds. Electro seed 17 compares Full10 with PackedDirect10 because the packed accuracy loss exceeded +5% in the original supplied and native endpoints. These exploratory blocks were selected after observing original results. The inputs and full reference masks come from the original signed blocks.

Keep the depth map fixed in each direction and evaluate two substitutions.

1. With supplied poses and intrinsics fixed, multiply the owner's depth by the donor's final scalar. Compare to the owner's signed supplied endpoint. Comparisons between depth owners with the same scalar and the same supplied cameras isolate the saved depth output at that readout.
2. With the owner's depth and final multiplier fixed, unproject with the donor's final predicted poses and intrinsics. Express each predicted rig in the supplied metric frame with its own final scalar and a global rigid transform. Compare to the owner's native endpoint, whose point map is equivalent to using the owner's metric rig up to global similarity.

Verify the original native, supplied and shared starting-scale point maps for both owners when recreating them on CPU. Rescore the signed original supplied point map of the first arm independently once per block. Fix the two directed mean distances and the same similarity and rigid ICP protocol for every alternative. The total is four newly scored alternatives and one exact point-map score check per block. Read no fresh references. Use one CPU thread on the quiet local host. These interventions measure output sensitivity after adaptation. The saved fields cannot show which operation created the changes during optimization.
