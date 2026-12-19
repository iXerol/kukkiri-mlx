from kukkiri.remaster import face_note


def test_no_faces_no_note():
    assert face_note([], 30.0) is None
    assert face_note(None, 30.0) is None


def test_times_and_wording():
    assert face_note([(60, 90)], 30.0) == ("1 face mosaic was left as it is on purpose (kukkiri does not restore "
                                           "faces): 0:00:02-0:00:03")
    note = face_note([(0, 30), (1800, 1830)], 30.0, start_s=600)
    assert note.startswith("2 face mosaics were") and note.endswith("0:10:00-0:10:01, 0:11:00-0:11:01")
    assert face_note([(108000, 108030)], 30.0).endswith("1:00:00-1:00:01")
    assert face_note([(i, i + 1) for i in range(25)], 30.0).endswith(", ...")
