import pytest

from kukkiri.remaster import HEVC_BITRATE_SHARE, RemasterConfig, _encode_cap

PIXELS = 1920 * 1080


def cap(src_codec, out="h264", bitrate=None, src=4_000_000, fitted=False, max_bitrate=50_000_000):
    cfg = RemasterConfig(codec=out, bitrate=bitrate, codec_fitted=fitted)
    return _encode_cap(cfg, src, src_codec, PIXELS, cfg.bitrate_factor, cfg.min_bitrate, max_bitrate)


@pytest.mark.parametrize("src_codec", ["hevc", "av1", "vp9"])
def test_an_efficient_source_written_as_h264_gets_more(src_codec):
    assert cap(src_codec) == int(4_000_000 / HEVC_BITRATE_SHARE)


@pytest.mark.parametrize("src_codec, out, want", [
    ("h264", "h264", 4_000_000),
    ("", "h264", 4_000_000),
    ("mpeg4", "h264", 4_000_000),
    ("hevc", "hevc", int(4_000_000 * HEVC_BITRATE_SHARE)),
    ("h264", "hevc", int(4_000_000 * HEVC_BITRATE_SHARE)),
])
def test_other_pairs_are_unchanged(src_codec, out, want):
    assert cap(src_codec, out) == want


def test_hevc_forced_by_the_frame_size_keeps_the_source_bitrate():
    assert cap("hevc", "hevc", fitted=True) == 4_000_000


def test_the_bitrate_asked_for_wins():
    assert cap("hevc", bitrate=3.5) == 3_500_000


def test_the_floor_and_the_ceiling_still_apply():
    assert cap("hevc", src=500_000) == 2_000_000
    assert cap("hevc", src=40_000_000) == 50_000_000
    assert cap("hevc", src=0) is None
