import os
from pathlib import Path
from string import Template

project_root = Path(os.environ["PROJECT_ROOT"])
release = os.environ["BUILD_RELEASE"] == "true"
app_id = "maastellasora"
app_label = "MaaStellaSora"
if not release:
    app_id = f"{app_id}.debug"
    app_label = f"{app_label} Debug"

template_path = Path(__file__).with_name("profile.yaml")
profile = Template(template_path.read_text(encoding="utf-8")).substitute(
    PROJECT_ROOT=project_root,
    APP_ID=app_id,
    APP_LABEL=app_label,
)
profile_path = project_root / "profile.yaml"
profile_path.write_text(profile, encoding="utf-8")
print("Generated profile:")
print(profile, end="")
