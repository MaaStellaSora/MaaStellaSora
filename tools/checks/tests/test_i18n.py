import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "agent"))
from tools.checks.check_i18n import ScanResult, check, imported_task_paths  # noqa: E402
from utils import logger as logger_module  # noqa: E402


class PipelineI18nTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        (self.root / "assets" / "interface" / "tasks").mkdir(parents=True)
        (self.root / "assets" / "resource" / "base").mkdir(parents=True)
        (self.root / "assets" / "i18n").mkdir(parents=True)
        (self.root / "agent" / "agent_config" / "i18n").mkdir(parents=True)

        self.interface = {
            "languages": {"zh_cn": "i18n/zh_cn.json"},
            "import": ["interface/tasks/tasks.json"],
        }
        self.task = {
            "option": {
                "Example": {
                    "pipeline_override": {
                        "OverrideNode": {
                            "focus": {
                                "Node.Action.Succeeded": {
                                    "content": "$interface.task.option.Example.pipeline_override.OverrideNode.focus.Node.Action.Succeeded",
                                    "display": "log",
                                }
                            }
                        }
                    }
                }
            }
        }
        self.pipeline = {
            "PipelineNode": {
                "focus": {
                    "Node.Action.Succeeded": "$pipeline.PipelineNode.focus.Node.Action.Succeeded"
                }
            }
        }
        self.translations = {
            "interface.task.option.Example.pipeline_override.OverrideNode.focus.Node.Action.Succeeded": "覆盖完成",
            "pipeline.PipelineNode.focus.Node.Action.Succeeded": "节点完成",
        }
        self._write_json("assets/interface.json", self.interface)
        self._write_json("assets/interface/tasks/tasks.json", self.task)
        self._write_json("assets/resource/base/pipeline.json", self.pipeline)
        self._write_json("assets/i18n/zh_cn.json", self.translations)
        self._write_json("agent/agent_config/i18n/zh_cn.json", {})

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_json(self, relative_path, value):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def test_scans_normal_pipeline_and_override_focus_templates(self):
        self.assertEqual(check(self.root), [])

    def test_reports_import_problems_once(self):
        self.interface["import"] = [
            "../escape.json",
            "../escape.json",
            "interface/tasks/broken.json",
            "interface/tasks/broken.json",
        ]
        self._write_json("assets/interface.json", self.interface)
        self._write_json("assets/resource/base/pipeline.json", {})
        self._write_json("assets/i18n/zh_cn.json", {})
        (self.root / "assets" / "interface" / "tasks" / "broken.json").write_text(
            "{ broken", encoding="utf-8"
        )

        findings = check(self.root)
        messages = [item.message for item in findings]

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages.count("import path escapes the assets directory"), 1)
        self.assertEqual(sum("cannot read JSON" in message for message in messages), 1)
        escape = next(item for item in findings if "escapes" in item.message)
        self.assertIn("import[0]", escape.location)

    def test_import_paths_keep_first_seen_order(self):
        self.interface["import"] = [
            "interface/tasks/first.json",
            "interface/tasks/second.json",
            "interface/tasks/../tasks/first.json",
            "interface/tasks/first.json",
        ]
        self._write_json("assets/interface.json", self.interface)
        self._write_json("assets/interface/tasks/first.json", {})
        self._write_json("assets/interface/tasks/second.json", {})

        result = ScanResult()
        paths = imported_task_paths(self.root, self.interface, result)

        self.assertEqual([path.name for path in paths], ["first.json", "second.json"])
        self.assertEqual(result.findings, [])

    def test_duplicate_valid_import_reports_finding_once(self):
        self.task["option"]["Example"]["pipeline_override"]["OverrideNode"]["focus"][
            "Node.Action.Succeeded"
        ]["content"] = "硬编码文案"
        self._write_json("assets/interface/tasks/tasks.json", self.task)
        self.interface["import"] = [
            "interface/tasks/tasks.json",
            "interface/tasks/tasks.json",
        ]
        self._write_json("assets/interface.json", self.interface)

        messages = [item.message for item in check(self.root)]

        self.assertEqual(
            messages.count("hardcoded Chinese in a Pipeline focus message"), 1
        )

    def test_reports_hardcoded_chinese_focus_content(self):
        self.task["option"]["Example"]["pipeline_override"]["OverrideNode"]["focus"][
            "Node.Action.Succeeded"
        ]["content"] = "硬编码文案"
        self._write_json("assets/interface/tasks/tasks.json", self.task)

        findings = check(self.root)

        self.assertTrue(
            any("hardcoded Chinese in a Pipeline focus message" in item.message for item in findings)
        )

    def test_requires_label_for_input_options_with_multiple_inputs(self):
        self.task["option"]["InputOption"] = {
            "type": "input",
            "inputs": [{}, {}],
        }
        self._write_json("assets/interface/tasks/tasks.json", self.task)

        findings = check(self.root)

        self.assertIn(
            "input option is displayed without a label; add an i18n label",
            [item.message for item in findings],
        )

    def test_requires_label_for_input_options_with_description(self):
        self.task["option"]["InputOption"] = {
            "type": "input",
            "inputs": [{}],
            "description": "Description",
        }
        self._write_json("assets/interface/tasks/tasks.json", self.task)

        findings = check(self.root)

        self.assertIn(
            "input option is displayed without a label; add an i18n label",
            [item.message for item in findings],
        )

    def test_single_input_option_without_description_does_not_require_label(self):
        self.task["option"]["InputOption"] = {
            "type": "input",
            "inputs": [{}],
        }
        self._write_json("assets/interface/tasks/tasks.json", self.task)

        findings = check(self.root)

        self.assertNotIn(
            "input option is displayed without a label; add an i18n label",
            [item.message for item in findings],
        )

    def test_ignores_language_specific_pipeline_files(self):
        self._write_json(
            "assets/interface/tasks/tasks_en.json",
            {
                "option": {
                    "Localized": {
                        "pipeline_override": {
                            "Node": {"focus": {"Node.Action.Succeeded": "硬编码文案"}}
                        }
                    }
                }
            },
        )
        self.interface["import"].append("interface/tasks/tasks_en.json")
        self._write_json("assets/interface.json", self.interface)
        self._write_json(
            "assets/resource/en/pipeline_en.json",
            {"LocalizedNode": {"focus": {"Node.Action.Succeeded": "硬编码文案"}}},
        )

        self.assertEqual(check(self.root), [])

    def test_resolves_symlinked_project_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            alias = Path(temp_dir) / "project"
            try:
                alias.symlink_to(self.root, target_is_directory=True)
            except (NotImplementedError, OSError) as error:
                self.skipTest(f"directory symlinks are unavailable: {error}")

            self.assertEqual(check(alias), [])

    def _write_agent_fixture(self, source, translations):
        source_path = self.root / "agent" / "custom" / "example.py"
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text(source, encoding="utf-8")
        self._write_json("agent/agent_config/i18n/zh_cn.json", translations)

    def test_scans_agent_log_keys_and_ignores_debug(self):
        self._write_agent_fixture(
            """
logger.info("$agent.example.ready")
logger.warning("$agent.example.warning")
self._handle_fatal_error(context, "$agent.example.failed")
messages = {"stop": "$agent.example.stopped"}
logger.error(messages[reason])
label = translate("$agent.example.label")
logger.debug("未处理的 Debug 文案")
""",
            {
                "agent.example.ready": "已就绪",
                "agent.example.warning": "注意",
                "agent.example.failed": "失败",
                "agent.example.stopped": "已停止",
                "agent.example.label": "选项",
            },
        )

        self.assertEqual(check(self.root), [])

    def test_reports_hardcoded_exception_log(self):
        self._write_agent_fixture(
            """
logger.exception("硬编码异常日志")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn(
            "hardcoded Chinese in an Agent info/warning/error/exception log", messages
        )

    def test_reports_hardcoded_exception_message_keyword(self):
        self._write_agent_fixture(
            """
logger.exception(msg="硬编码异常日志")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn(
            "hardcoded Chinese in an Agent info/warning/error/exception log", messages
        )

    def test_reports_static_exception_log_without_key(self):
        self._write_agent_fixture(
            """
logger.exception("Movement failed")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("static exception log without an i18n key", messages)

    def test_scans_keyed_exception_log(self):
        self._write_agent_fixture(
            """
logger.exception("$agent.example.exception")
""",
            {"agent.example.exception": "异常"},
        )

        self.assertEqual(check(self.root), [])

    def test_reports_static_english_fstring_exception_without_key(self):
        self._write_agent_fixture(
            """
logger.exception(f"Movement failed")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("static exception log without an i18n key", messages)

    def test_ignores_starred_args_and_reads_msg_keyword(self):
        self._write_agent_fixture(
            """
logger.exception(*(), msg="Movement failed")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("static exception log without an i18n key", messages)

    def test_reports_fstring_with_constant_expression_exception(self):
        self._write_agent_fixture(
            """
logger.exception(f"{'Movement failed'}")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("static exception log without an i18n key", messages)

    def test_ignores_starred_positional_without_msg_keyword(self):
        self._write_agent_fixture(
            """
logger.exception(*args, "format")
""",
            {},
        )

        self.assertEqual(check(self.root), [])

    def test_reports_fstring_with_conversion_or_format_exception(self):
        self._write_agent_fixture(
            """
logger.exception(f"{'Movement failed'!r:>10}")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("static exception log without an i18n key", messages)

    def test_reports_composed_fstring_key(self):
        self._write_agent_fixture(
            """
logger.exception(f"$agent.example.{'key'}")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn(
            "f-string i18n key must be a plain string literal", messages
        )

    def test_reports_dynamic_composed_fstring_key(self):
        self._write_agent_fixture(
            """
logger.exception(f"$agent.example.{key}")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("f-string i18n key must be a plain string literal", messages)

    def test_reports_non_string_constant_exception_fstring(self):
        self._write_agent_fixture(
            """
logger.exception(f"{123}")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("static exception log without an i18n key", messages)

    def test_large_format_width_does_not_exhaust_checker(self):
        self._write_agent_fixture(
            """
logger.exception(f"{'Movement failed':>1000000000}")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("static exception log without an i18n key", messages)

    def test_reports_unpacked_msg_mapping(self):
        self._write_agent_fixture(
            """
logger.exception(**{"msg": "Movement failed"})
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("static exception log without an i18n key", messages)

    def test_reports_unknown_unpacked_exception_message(self):
        self._write_agent_fixture(
            """
logger.exception(**kwargs)
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("exception log message cannot be determined", messages)

    def test_reports_empty_starred_then_message(self):
        self._write_agent_fixture(
            """
logger.exception(*(), "Movement failed")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn("static exception log without an i18n key", messages)

    def test_does_not_report_english_non_exception_logs(self):
        self._write_agent_fixture(
            """
logger.info("Ready")
logger.error("Movement failed")
logger.info(f"ready: {value}")
""",
            {},
        )

        self.assertEqual(check(self.root), [])

    def test_reports_chinese_in_fstring(self):
        self._write_agent_fixture(
            """
logger.info(f"失败: {value}")
""",
            {},
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn(
            "hardcoded Chinese in an Agent info/warning/error/exception log", messages
        )

    def test_reports_hardcoded_agent_log_and_translation_coverage(self):
        self._write_agent_fixture(
            """
logger.info("硬编码日志")
logger.error("$agent.example.missing")
""",
            {
                "agent.example.unused": "未使用",
            },
        )

        messages = [item.message for item in check(self.root)]

        self.assertIn(
            "hardcoded Chinese in an Agent info/warning/error/exception log", messages
        )
        self.assertIn(
            "missing translation for locale zh_cn: agent.example.missing",
            messages,
        )
        self.assertIn(
            "unused translation for locale zh_cn: agent.example.unused",
            messages,
        )

    def test_debug_only_keys_are_optional_and_not_unused(self):
        self._write_agent_fixture(
            """
logger.debug("$agent.example.missing")
self.logger.debug("$agent.example.available")
logger.debug(translate("$agent.example.debug_fragment"))
""",
            {"agent.example.available": "调试信息"},
        )

        self.assertEqual(check(self.root), [])

    def test_debug_does_not_exempt_a_key_used_in_user_logs(self):
        self._write_agent_fixture(
            """
logger.debug("$agent.example.shared")
logger.warning("$agent.example.shared")
""",
            {},
        )

        self.assertIn(
            "missing translation for locale zh_cn: agent.example.shared",
            [item.message for item in check(self.root)],
        )

    def test_error_mapping_and_inline_translate_still_require_coverage(self):
        self._write_agent_fixture(
            """
messages = {"stop": "$agent.example.stopped"}
logger.error(messages[reason])
label = translate("$agent.example.label")
""",
            {},
        )

        self.assertCountEqual(
            [item.message for item in check(self.root)],
            [
                "missing translation for locale zh_cn: agent.example.stopped",
                "missing translation for locale zh_cn: agent.example.label",
            ],
        )


class InlineTranslationTests(unittest.TestCase):
    def test_missing_key_is_returned_unchanged(self):
        with patch.dict(logger_module._TRANSLATIONS, {}, clear=True):
            for key in ("$agent.example.missing", "agent.example.missing"):
                with self.subTest(key=key):
                    self.assertEqual(logger_module.translate(key, name="测试"), key)

    def test_existing_translation_interpolates_variables(self):
        with patch.dict(
            logger_module._TRANSLATIONS, {"agent.example.ready": "{name}已就绪"}, clear=True
        ):
            self.assertEqual(logger_module.translate("$agent.example.ready", name="测试"), "测试已就绪")


if __name__ == "__main__":
    unittest.main()
