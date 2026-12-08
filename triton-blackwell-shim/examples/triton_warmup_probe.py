import json
from triton_blackwell_shim.doctor import gather_report

print(json.dumps(gather_report(run_warmup=True), indent=2, sort_keys=True))
