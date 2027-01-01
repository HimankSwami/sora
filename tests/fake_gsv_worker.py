"""The real GSV worker process with a stand-in engine, so tests need no weights or GPU."""
import sys
import time

from sora.modules import tts_gsv_worker


class FakeEngine:
    def __init__(self, config):
        print("noise on stdout during load")  # must not corrupt the frames
        if "fail" in sys.argv:
            raise RuntimeError("bad weights")

    def stream(self, text, emotion):
        print("noise on stdout during synthesis")
        for i in range(500 if "long" in text else 2):
            if "hang" in text:
                time.sleep(60)
            time.sleep(0.01)
            yield 32000, bytes([i % 256, 0]) * 320


if __name__ == "__main__":
    tts_gsv_worker.main(FakeEngine)
