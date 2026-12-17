"""Frame analysis on Maa's bounded Pipeline recognition loop."""
from .interactor import Interactor


def read_until(context, observe, *, initial_image=None):
    """Read using the Context that owns each frame; None means incomplete."""
    if context.tasker.stopping:
        return None
    if initial_image is not None:
        result = observe(context, initial_image)
        if context.tasker.stopping or result is not None:
            return None if context.tasker.stopping else result
    return Interactor.observe_frame(context, "星塔_神经网络_交互_重读", observe)


def with_frame_context(reader, observe):
    """Reuse a stateful reader while keeping recognition inside the frame scope."""
    def callback(context, image):
        parent = reader.context
        reader.context = context
        try:
            return observe(image)
        finally:
            reader.context = parent
    return callback
