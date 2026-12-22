from pathlib import Path


def playable(part: Path) -> bool:
    """Wait for the first complete media fragment in our growing MP4."""
    try:
        with part.open("rb") as stream:
            end = stream.seek(0, 2)
            stream.seek(0)
            initialized = fragment = False
            while stream.tell() + 8 <= end:
                offset = stream.tell()
                header = stream.read(8)
                if len(header) != 8:
                    break
                size = int.from_bytes(header[:4], "big")
                kind = header[4:]
                if size == 1:
                    extended = stream.read(8)
                    if len(extended) != 8:
                        break
                    size = int.from_bytes(extended, "big")
                if size < stream.tell() - offset or offset + size > end:
                    break
                if kind == b"moov":
                    initialized = True
                elif kind == b"moof" and initialized:
                    fragment = True
                elif kind == b"mdat" and fragment:
                    return offset + size > stream.tell()
                stream.seek(offset + size)
    except OSError:
        pass
    return False
