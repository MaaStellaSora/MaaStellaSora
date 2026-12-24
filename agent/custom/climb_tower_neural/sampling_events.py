"""Maa's supported Agent event sinks. Callbacks only record; they issue no RPCs."""
from maa.context import ContextEventSink
from maa.tasker import TaskerEventSink

from . import TASK_ENTRY


class TowerContextSink(ContextEventSink):
    def __init__(self, collector):
        self.collector = collector

    def on_raw_notification(self, context, msg, details):
        collector = self.collector
        if not collector.recording:
            return
        if msg == "Node.Action.Succeeded" and details.get("name") == "星塔_神经网络_结算保存":
            collector.settlement_seen = True
            collector.emit("lifecycle_observed", lifecycle_type="settlement_save")
            return
        if msg != "Node.PipelineNode.Succeeded":
            return
        # The outer name is the node whose next list matched this result.
        name = (details.get("node_details") or {}).get("name")
        kind = {
            "星塔_节点_商店_商店主流程_agent": "shop_action_completed",
            "星塔_神经网络_商店_普通离店已确认": "shop_leave",
            "星塔_神经网络_商店_核心潜能离店已确认": "shop_leave",
            "星塔_记录界面_读取数值_agent": "settlement_page",
        }.get(name)
        if kind:
            collector.emit("lifecycle_observed", lifecycle_type=kind)


class TowerTaskSink(TaskerEventSink):
    """Registered with the names: the first task starts before its preparation loads the runtime."""

    def __init__(self, runtime=None):
        self.task_id = None
        self.runtime = runtime

    def on_raw_notification(self, tasker, msg, details):
        if msg == "Tasker.Task.Starting":
            if self.runtime is not None:
                self.runtime.collector.revoke_upload()
                self.runtime.finish_task("next_task_started")
            self.task_id = details["task_id"] if details.get("entry") == TASK_ENTRY else None
            return
        if (msg not in ("Tasker.Task.Succeeded", "Tasker.Task.Failed") or self.task_id is None
                or details.get("task_id") != self.task_id):
            return
        # A tasker RPC here can dispatch the next task's Starting before we archive this one.
        self.task_id = None
        if self.runtime is None:
            return
        reason = details.get("reason")
        framework_status = "succeeded" if msg.endswith("Succeeded") else "failed"
        status = "stopped" if reason == "cancelled" else framework_status
        task_status = {"status": status, "framework_status": framework_status}
        if status == "failed" and reason:
            task_status["framework_reason"] = reason
        self.runtime.finish_task("task_end", task_status=task_status)
