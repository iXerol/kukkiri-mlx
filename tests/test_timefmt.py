from kukkiri.timefmt import hms


def test_hms_always_shows_hours_minutes_and_seconds():
    assert hms(0) == "0:00:00"
    assert hms(59.9) == "0:00:59"
    assert hms(65) == "0:01:05"
    assert hms(3661) == "1:01:01"
    assert hms(90000) == "25:00:00"
    assert hms(-3) == "0:00:00"
    assert hms(37.54, 1) == "0:00:37.5"
