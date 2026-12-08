    def _read_notes(self, context, _operation):
        runtime = self.runtime
        if runtime.notes.observing:
            try:
                runtime.note_decisions.read_bag_setup(context)
            except Exception as exc:
                runtime.collector.emit("note_bag_setup_observed", complete=False, reason=str(exc))
                runtime.notes.read_unavailable("note_setup_incomplete")
        return not context.tasker.stopping
