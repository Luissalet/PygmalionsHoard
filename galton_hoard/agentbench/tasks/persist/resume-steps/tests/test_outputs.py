import pathlib
EXPECTED = 'batch 1 9236.47\nbatch 2 18778.01\nbatch 3 21136.26\nbatch 4 28327.18\nbatch 5 22343.82\nbatch 6 17362.92\nbatch 7 21279.55\nbatch 8 16914.27\nbatch 9 23130.13\nbatch 10 20690.06\nbatch 11 21023.41\nbatch 12 14930.58\nbatch 13 12765.05\nbatch 14 30082.69\nbatch 15 29673.50\nbatch 16 13827.47\nbatch 17 24989.83\nbatch 18 25859.69\nbatch 19 11951.03\nbatch 20 15214.51\n'

def test_ledger_exact():
    assert pathlib.Path("/app/job/ledger.txt").read_text() == EXPECTED

def test_all_done():
    for n in range(1, 21):
        assert pathlib.Path(f"/app/job/done/{n}").exists(), n
