"""CPU contract checks for the two-slot, single-consumer packet replay."""

from dataclasses import replace
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from time import perf_counter, sleep
import unittest
import weakref

import numpy as np

from tco_robot_stream import Packet, array_signature, load_packet, replay, sha_file


class ReplayTests(unittest.TestCase):
    def test_lookahead_never_gets_more_than_one_packet_ahead(self):
        packets = [Packet(Path(str(i)), {"slug": str(i)}) for i in range(4)]
        owner = get_ident()
        ready = [Event() for _ in packets]
        consuming = [Event() for _ in packets]
        seen = []
        live = []

        def prepare(packet):
            self.assertNotEqual(get_ident(), owner)
            index = int(packet.job["slug"])
            if index:
                self.assertTrue(consuming[index - 1].wait(2))
                sleep(0.002)
            data = np.array([index])
            live.append(weakref.ref(data))
            self.assertLessEqual(sum(ref() is not None for ref in live), 2)
            ready[index].set()
            return data, str(index), data.nbytes

        def consume(job, data):
            self.assertEqual(get_ident(), owner)
            index = int(job["slug"])
            consuming[index].set()
            self.assertEqual(int(data[0]), index)
            if index + 1 < len(packets):
                self.assertTrue(ready[index + 1].wait(2))
            if index + 2 < len(packets):
                self.assertFalse(ready[index + 2].is_set())
            seen.append(index)
            return dict(map_cpu_ready_at=perf_counter())

        block = replay(packets, prepare, consume, lookahead=True)
        self.assertEqual(block["decoded_capacity"], 2)
        self.assertEqual(seen, list(range(len(packets))))
        self.assertTrue(all(row["prep_overlapping_previous_service_seconds"] > 0 for row in block["windows"][1:]))
        self.assertGreaterEqual(block["pipeline_drained_seconds"], block["makespan_seconds"])
        gc.collect()
        self.assertTrue(all(ref() is None for ref in live))

    def test_packet_pins_and_fields(self):
        rgb = np.zeros((5, 3, 14, 518), dtype=np.float32)
        extrs = np.zeros((5, 3, 4), dtype=np.float32)
        intrs = np.zeros((5, 3, 3), dtype=np.float32)
        digest = array_signature(dict(rgb=rgb, poses=extrs, intrinsics=intrs))
        job = dict(slug="fixture", raster=[14, 518], frames=[0, 1, 2, 3, 4], input_sha256=digest)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "packet.npz"
            np.savez(path, images=rgb, extrs=extrs, intrs=intrs)
            packet = Packet(path, dict(job, input_file_sha256=sha_file(path)))
            prepare = load_packet
            consume = lambda _job, supplied: dict(map_cpu_ready_at=perf_counter(), fields=sorted(supplied))
            serial = replay([packet] * 2, prepare, consume, lookahead=False, arrival_interval=0.01)
            pipelined = replay([packet] * 2, prepare, consume, lookahead=True, arrival_interval=0.01)
            for a, b in zip(serial["windows"], pipelined["windows"], strict=True):
                self.assertAlmostEqual(a["source_ready"], b["source_ready"], places=6)
                self.assertEqual(a["input_sha256"], b["input_sha256"])
                self.assertEqual(a["input_sha256"], digest)
                self.assertEqual(a["consumer_receipt"]["fields"], ["extrs", "images", "intrs"])
                self.assertEqual(a["consumer_receipt"], b["consumer_receipt"])
            np.savez(path, images=rgb, extrs=extrs, intrs=intrs, depths=np.zeros(1))
            with self.assertRaisesRegex(ValueError, "packet bytes"):
                load_packet(packet)
            with self.assertRaisesRegex(ValueError, "packet members"):
                load_packet(replace(packet, job=dict(job, input_file_sha256=sha_file(path))))


if __name__ == "__main__":
    unittest.main()
