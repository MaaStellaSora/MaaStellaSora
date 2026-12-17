import io
import json
import re
import sys
import zipfile

apk_path, badging_path, expected_version, expected_package_id = sys.argv[1:]
with open(badging_path, encoding="utf-8") as file:
    badging = file.read()
package = re.search(
    r"^package: name='([^']+)' versionCode='([^']+)' versionName='([^']*)'",
    badging,
    re.MULTILINE,
)
if package is None:
    raise SystemExit("Could not read APK package/version from aapt output")
if package.group(1) != expected_package_id:
    raise SystemExit(
        f"APK package id {package.group(1)!r} != expected {expected_package_id!r}"
    )
if package.group(3) != expected_version:
    raise SystemExit(
        f"APK versionName {package.group(3)!r} != expected {expected_version!r}"
    )

with zipfile.ZipFile(apk_path) as apk:
    apk_names = set(apk.namelist())
    required_libraries = {
        "lib/arm64-v8a/libMaaFramework.so",
        "lib/arm64-v8a/libMaaUtils.so",
        "lib/arm64-v8a/libMaaAndroidNativeControlUnit.so",
    }
    missing_libraries = required_libraries - apk_names
    if missing_libraries:
        raise SystemExit(f"APK is missing native libraries: {sorted(missing_libraries)}")
    try:
        pi_archive = apk.read("assets/pi.zip")
    except KeyError as error:
        raise SystemExit("APK is missing assets/pi.zip") from error

with zipfile.ZipFile(io.BytesIO(pi_archive)) as pi:
    pi_names = set(pi.namelist())
    if "interface.json" not in pi_names:
        raise SystemExit("PI archive is missing root interface.json")
    if "LICENSE" not in pi_names:
        raise SystemExit("PI archive is missing LICENSE")
    interface = json.loads(pi.read("interface.json"))
    if interface.get("version") != expected_version:
        raise SystemExit(
            f"PI version {interface.get('version')!r} != expected {expected_version!r}"
        )
    expected_welcome = ["welcome_android.md", "welcome.md"]
    welcome = interface.get("welcome")
    if welcome != expected_welcome:
        raise SystemExit(
            f"PI welcome {welcome!r} != expected {expected_welcome!r}"
        )
    for path in welcome:
        if path not in pi_names:
            raise SystemExit(
                f"PI archive is missing the configured welcome file: {path}"
            )
    for path in interface.get("import", []):
        if path not in pi_names:
            raise SystemExit(f"PI archive is missing imported file: {path}")
    for path in interface.get("languages", {}).values():
        if path not in pi_names:
            raise SystemExit(f"PI archive is missing translation file: {path}")
    for resource in interface.get("resource", []):
        for path in resource.get("path", []):
            if not any(name.startswith(path.rstrip("/") + "/") for name in pi_names):
                raise SystemExit(f"PI archive has no files under resource path: {path}")
    if "agent/main.py" not in pi_names:
        raise SystemExit("PI archive is missing agent/main.py")
    required_ocr_files = {
        "resource/base/model/ocr/det.onnx",
        "resource/base/model/ocr/rec.onnx",
        "resource/base/model/ocr/keys.txt",
        "resource/kr/model/ocr/det.onnx",
        "resource/kr/model/ocr/rec.onnx",
        "resource/kr/model/ocr/keys.txt",
        "resource/kr/model/ocr/LICENSE",
    }
    missing_ocr_files = required_ocr_files - pi_names
    if missing_ocr_files:
        raise SystemExit(
            f"PI archive is missing OCR model files: {sorted(missing_ocr_files)}"
        )

print(
    f"Verified APK {package.group(1)} {package.group(3)} "
    f"with PI version {expected_version}"
)
