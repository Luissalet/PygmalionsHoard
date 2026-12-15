import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import t_ledger, t_missing, t_flaky, t_pack, t_intervals, t_biglog, t_release, t_resume, t_rpn, t_migrate
root = Path(sys.argv[1])
shutil.rmtree(root, ignore_errors=True)
for m in (t_ledger, t_missing, t_flaky, t_pack, t_intervals, t_biglog, t_release, t_resume, t_rpn, t_migrate):
    m.task(root)
print(sorted(p.name for p in root.iterdir()))
