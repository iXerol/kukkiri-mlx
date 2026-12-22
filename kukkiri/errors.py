

from __future__ import annotations

from kukkiri.timefmt import hms


class FFmpegError(Exception):
    pass


class SourceDecodeError(FFmpegError):
    pass


class NoVideoTrack(FFmpegError):
    pass


class SourceTruncated(SourceDecodeError):

    def __init__(self, decoded: int, expected: int, fps: float, detail: str = ""):
        self.decoded, self.expected, self.fps = decoded, expected, fps
        at = hms(decoded / fps) if fps else f"frame {decoded}"
        message = f"source unreadable after {at} ({decoded} of {expected} frames decoded)"
        super().__init__(f"{message}: {detail}" if detail else message)


class NotEnoughDisk(OSError):
    pass


class Explained(Exception):
    pass


class AlreadyRemasteredError(Exception):
    pass


class NotRemasterableError(Exception):
    pass
