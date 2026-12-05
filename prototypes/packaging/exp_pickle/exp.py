import sys, subprocess, json, time, pickle, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import joblib, cloudpickle, pandas as pd
import automl_runtime
PY = sys.executable
model = joblib.load(ROOT / "out/breast_cancer/model.joblib")
iso = Path(__file__).parent / "isolated"; iso.mkdir(exist_ok=True)
sample = ROOT / "out/breast_cancer/tests/data/sample_input.csv"
def run(code):
    r = subprocess.run([PY, "-I", "-c", code], capture_output=True, text=True, cwd=iso)
    return (r.stdout.strip() or r.stderr.strip().splitlines()[-1])[:200]
LOADER = "import pandas as pd;X=pd.read_csv(%r,dtype=str);print('OK', m.predict(X)[:3].tolist())" % str(sample)
# A: plain joblib, runtime NOT importable
joblib.dump(model, iso / "plain.joblib")
print("A plain joblib w/o runtime  :", run("import joblib;m=joblib.load('plain.joblib');" + LOADER))
# B: cloudpickle by value
cloudpickle.register_pickle_by_value(automl_runtime)
t=time.time(); (iso/"byvalue.pkl").write_bytes(cloudpickle.dumps(model)); 
print("B cloudpickle by-value      :", run("import pickle;m=pickle.load(open('byvalue.pkl','rb'));" + LOADER), f"size={(iso/'byvalue.pkl').stat().st_size}")
cloudpickle.unregister_pickle_by_value(automl_runtime)
# C: skops
import skops.io as sio
sio.dump(model, iso / "m.skops")
print("C skops w/o runtime         :", run("import skops.io as s;m=s.load('m.skops',trusted=s.get_untrusted_types(file='m.skops'));" + LOADER))
print("C' skops untrusted types    :", sio.get_untrusted_types(file=iso / "m.skops")[:6])
# D: vendored runtime next to model (our solution)
import shutil; shutil.copytree(ROOT/"src/automl_runtime", iso/"automl_runtime", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
print("D joblib + vendored runtime :", run("import sys;sys.path.insert(0,'.');import joblib;m=joblib.load('plain.joblib');" + LOADER))
