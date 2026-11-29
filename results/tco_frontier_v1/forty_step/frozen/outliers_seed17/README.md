# Five-room surface errors at seed 17

![Mean accuracy and completeness errors in millimetres for frozen VGGT, standard forty-update TCO and the optimized method on five rooms. Courtyard has the largest errors.](absolute_errors.png)

Courtyard's supplied-camera reconstruction goes from **341 / 302 mm** accuracy / completeness error for frozen VGGT to **494 / 404 mm** for standard TCO40 and **975 / 803 mm** for optimized TCO40. Electro moves in the opposite direction, from **111 / 95.1 mm** frozen to **45.4 / 44.0 mm** standard and **41.7 / 40.0 mm** optimized. The five-room figure describes one adaptation seed and uses the final calibrated depth scale. It does not establish the cause of the error difference. [Vector PDF](absolute_errors.pdf)

Each point is a mean nearest-surface distance after the benchmark alignment. Accuracy measures reconstruction to reference. Completeness reverses the direction. Both axes use the same logarithmic millimetre scale. The 600-second standard-method timeouts on Chess and Office produced no surfaces. Their frozen and optimized results remain visible. [Five-room frozen score release](../baselines_05.md)

The signed source JSON SHA-256 is `0ee7f09c8b8b23c795074dcdea56c470b4d4e038e671b4bec5f641167333b709`. The figure receipt records all 26 measured errors at their original precision, the timeout receipts and the exported PNG and PDF hashes. [Figure receipt](figure_receipt.json)
