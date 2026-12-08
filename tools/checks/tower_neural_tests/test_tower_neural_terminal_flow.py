        self.assertEqual(base[waiting]["timeout"], 6000)
        self.assertNotIn("on_error", base[waiting])
        sink.task_id = 7
        sink.on_raw_notification(SimpleNamespace(stopping=False), "Tasker.Task.Succeeded",
                                 {"task_id": 7, "reason": "cancelled"})
        collector.emit.assert_called_once_with("task_end", status="stopped", framework_status="succeeded")
        collector.finish_at_boundary.assert_called_once_with("task_ended_without_settlement",
            task_status={"status": "stopped", "framework_status": "succeeded"})
        runtime.notes.finish.assert_called_once_with("task_end", final=True)
        collector.finish_at_boundary.reset_mock()
        runtime.notes.finish.reset_mock()
        runtime.task_open = True
        sink.task_id = 8
        sink.on_raw_notification(SimpleNamespace(stopping=False), "Tasker.Task.Succeeded", {"task_id": 8})
        runtime.notes.finish.assert_called_once_with("task_restart", final=True)
        collector.finish_at_boundary.assert_not_called()
