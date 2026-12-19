

from __future__ import annotations

from kukkiri.timefmt import hms


class FFmpegError(Exception):
    pass


class SourceTruncated(FFmpegError):

    def __init__(self, decoded: int, expected: int, fps: float):
        self.decoded, self.expected, self.fps = decoded, expected, fps
        at = hms(decoded / fps) if fps else f"frame {decoded}"
        super().__init__(f"source unreadable after {at} ({decoded} of {expected} frames decoded)")


class NotEnoughDisk(OSError):
    pass


class Explained(Exception):
    pass


class AlreadyRemasteredError(Exception):
    pass


class NotRemasterableError(Exception):
    pass
