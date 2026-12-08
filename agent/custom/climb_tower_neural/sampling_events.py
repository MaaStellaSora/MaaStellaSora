"""Maa's supported Agent event sinks. Callbacks only record; they issue no RPCs."""
from maa.context import ContextEventSink
from maa.tasker import TaskerEventSink

from . import TASK_ENTRY


class TowerContextSink(ContextEventSink):
    def __init__(self, collector):
        self.collector = collector

    def on_raw_notification(self, context, msg, details):
        collector = self.collector
        if msg == "Node.Action.Succeeded" and details.get("name") == "星塔_神经网络_结算保存":
            collector.settlement_seen = True
            collector.emit("lifecycle_observed", lifecycle_type="settlement_save")
            return
            if name == "星塔_节点_进行对话选择_agent":
                collector.event_clicked(name)
        if msg != "Node.PipelineNode.Succeeded":
            return
        # The outer name is the node whose next list matched this result.
        name = (details.get("node_details") or {}).get("name")
        kind = {
            "星塔_节点_商店_商店主流程_agent": "shop_action_completed",
            "星塔_神经网络_商店_普通离店已确认": "shop_leave",
            "星塔_记录界面_读取数值_agent": "settlement_page",
        }.get(name)
        if kind:
            collector.emit("lifecycle_observed", lifecycle_type=kind)


class TowerTaskSink(TaskerEventSink):
    def __init__(self, collector, notes=None, runtime=None):
        self.collector = collector
        self.task_id = None
        self.notes = notes
        self.runtime = runtime

    def on_raw_notification(self, tasker, msg, details):
        if msg == "Tasker.Task.Starting":
            if self.collector.upload and self.collector.upload.consent_enabled:
                self.collector.upload.set_consent(False)
            if self.runtime and self.runtime.task_open:
                if self.notes:
                    self.notes.finish("next_task_started")
                self.collector.finish_at_boundary("next_task_started")
                self.runtime.finish_task()
                self.collector.enabled = False
            self.task_id = details["task_id"] if details.get("entry") == TASK_ENTRY else None
            return
        if (msg not in ("Tasker.Task.Succeeded", "Tasker.Task.Failed") or self.task_id is None
                or details.get("task_id") != self.task_id):
            return
        if self.collector.enabled:
            if self.notes:
                self.notes.finish("task_end")
            self.collector.finish_at_boundary("task_ended_without_settlement")
            self.collector.enabled = False
        if self.runtime:
            self.runtime.finish_task()
        framework_status = "succeeded" if msg.endswith("Succeeded") else "failed"
        cancelled = details.get("reason") == "cancelled" or tasker.stopping
        self.runtime.finish_task("task_end", task_status={
            "status": "stopped" if cancelled else framework_status,
            "framework_status": framework_status,
        })
        self.task_id = None
