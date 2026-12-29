"""Publish the final UI wallet read independently of research persistence."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tower_temp_directory import TowerTempDirectory


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural.interactor import Interactor
from custom.climb_tower_neural.maa_hook import ValueModelRuntime
from custom.climb_tower_neural.ocr_number import assess_amount
from custom.climb_tower_neural.purchase_evidence import purchase_wallet_evidence
from custom.climb_tower_neural import sampling_data, sampling_journal
from custom.climb_tower_neural.session import RunSession


def runtime_with(session, collector):
    # Exercise the real runtime boundary without constructing an unrelated model.
    runtime = ValueModelRuntime.__new__(ValueModelRuntime)
    runtime.session, runtime.collector = session, collector
    return runtime


class TowerNeuralWalletObservationTests(unittest.TestCase):
    def test_a_zero_read_as_the_letter_c_is_an_empty_wallet(self):
        self.assertEqual(assess_amount(["C"], [("C", .97)]), (0, "ok", ()))

    def test_live_zero_is_published_before_recording_even_when_disabled_or_append_fails(self):
        for recording in ("enabled", "disabled", "write_failed"):
            with self.subTest(recording=recording), TowerTempDirectory() as directory:
                session = RunSession()
                session.begin_run()
                collector = sampling_data.SamplingCollector(Path(directory), Mock(), session=session)
                collector.begin_task("cn", recording=recording != "disabled")
                collector.start_intent("start", collector.session.prepare_run())
                collector.confirm_start("entered")
                runtime = runtime_with(session, collector)
                rows = [SimpleNamespace(text="0", score=.99, box=[35, 20, 40, 20])]
                reading = SimpleNamespace(hit=True, all_results=rows, filtered_results=rows, reco_id=31)
                node = dict(recognition=dict(param=dict(roi=[20, 10, 160, 40], only_rec=True,
                                                       threshold=.85)),
                            attach=dict(strict_number_reading=True))
                context = SimpleNamespace(tasker=SimpleNamespace(stopping=False,
                    controller=SimpleNamespace(cached_image=object())),
                    get_node_data=Mock(return_value=node), run_recognition=Mock(return_value=reading))
                append_record = sampling_journal.append_record

                def append(path, data):
                    self.assertEqual(session.current_wallet_observation["coin"], 0)
                    if recording == "write_failed":
                        raise OSError("journal unavailable")
                    return append_record(path, data)

                with patch.object(sampling_journal, "append_record", side_effect=append) as write:
                    with collector.reads.capture("wallet") as read:
                        self.assertEqual(Interactor(collector.context(context),
                            on_wallet=runtime.observe_wallet).get_current_coin(), 0)
                current = session.current_wallet_observation
                self.assertTrue(current["coin_complete"])
                self.assertTrue(current["observation_id"])
                self.assertNotIn("record_id", current)
                if recording == "disabled":
                    write.assert_not_called()
                    self.assertIsNone(collector.last_wallet)
                else:
                    write.assert_called_once()
                    self.assertIs(read.wallet, collector.last_wallet)
                    if recording == "write_failed":
                        collector.logger.error.assert_called()
                        self.assertIsNone(collector.last_wallet["record_id"])
                    else:
                        self.assertEqual(collector.last_wallet["record_id"], current["observation_id"])

    def test_purchase_wallet_from_another_thread_precedes_nested_refresh_without_recording(self):
        with TowerTempDirectory() as directory, ThreadPoolExecutor(max_workers=1) as callback:
            session = RunSession()
            session.begin_run()
            collector = sampling_data.SamplingCollector(Path(directory), Mock(), session=session)
            runtime = runtime_with(session, collector)
            before = runtime.observe_wallet(dict(coin=410, coin_complete=True, recognition_status="ok"))
            with session.purchase_wallet_capture("buy") as capture:
                with session.action_scope(operation_id="buy"):
                    missing = runtime.observe_wallet(dict(coin=None, coin_complete=False,
                                                         recognition_status="missing"))
                    purchased = callback.submit(runtime.observe_wallet,
                        dict(coin=310, coin_complete=True, recognition_status="ok")).result(timeout=5)
                    repeated = runtime.observe_wallet(dict(coin=310, coin_complete=True, recognition_status="ok"))
                    with session.action_scope(operation_id="refresh"):
                        refreshed = runtime.observe_wallet(dict(coin=290, coin_complete=True,
                                                               recognition_status="ok"))
                evidence = purchase_wallet_evidence("buy", 100, capture["wallets"],
                    before_wallet=capture["before_wallet"], pipeline_wallet=capture["pipeline_wallet"])
            self.assertEqual(purchased["operation_id"], "buy")
            self.assertEqual(capture["wallets"], [missing, purchased, repeated])
            self.assertEqual(capture["before_wallet"], before)
            self.assertEqual((evidence["coins_before"], evidence["coins_after"],
                              evidence["purchase_debit"], evidence["pipeline_coins_after"]),
                             (410, 310, 100, 290))
            self.assertTrue(evidence["debit_confirmed"])
            self.assertEqual(evidence["wallet_observation_id"], purchased["observation_id"])
            self.assertEqual(evidence["pipeline_wallet_observation_id"], refreshed["observation_id"])
            self.assertIsNone(collector.last_wallet)


if __name__ == "__main__":
    unittest.main()
