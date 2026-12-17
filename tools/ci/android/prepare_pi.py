import json
import os
import sys
from pathlib import Path

project_root = Path(os.environ["PROJECT_ROOT"])
sys.path.insert(0, str(project_root / "tools/ci"))
from package_common import copy_agent_files, copy_tree, require_file

pi_root = Path(sys.argv[1])
version = sys.argv[2]
copy_tree(project_root / "assets", pi_root)
copy_agent_files(project_root, pi_root, include_neural_model=False)
require_file(pi_root / "agent/main.py")
interface_path = pi_root / "interface.json"
interface = json.loads(interface_path.read_text(encoding="utf-8"))
interface["agent"]["child_args"] = ["-u", "./agent/main.py"]
interface["version"] = version
interface["welcome"] = ["welcome_android.md", "welcome.md"]

for imported in interface.get("import", []):
    if not (pi_root / imported).is_file():
        raise FileNotFoundError(f"interface import does not exist: {imported}")
for resource in interface.get("resource", []):
    for relative_path in resource.get("path", []):
        if not (pi_root / relative_path).is_dir():
            raise FileNotFoundError(f"resource path does not exist: {relative_path}")
for controller in interface.get("controller", []):
    for relative_path in controller.get("attach_resource_path", []):
        if not (pi_root / relative_path).is_dir():
            raise FileNotFoundError(
                f"controller resource path does not exist: {relative_path}"
            )

interface_path.write_text(
    json.dumps(interface, ensure_ascii=False, indent=4) + "\n",
    encoding="utf-8",
)
print(f"Prepared Android PI version {version}")
