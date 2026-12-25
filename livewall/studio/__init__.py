"""LiveWall Studio: seven lessons that a class plays with bare hands. Agent-owned (system side).

    python -m livewall studio --scene field --input mouse

Nothing here is a measurement. It reads no log, no calibration and no tracker of the measuring commands, and those never
import it. What is drawn comes from a simulation; what is taught is computed from the same state (scenes/base.py).

    inputs/     mouse, script or camera -> contract.Observation -> hub.Hub -> contract.Controls
    engine.py   Session: fixed steps, the scene, the three states of a lesson -> paint.Frame
    render_*.py paint.Frame -> picture, on the graphics card or on the processor
    window_*.py picture -> the laptop's window, and the wall after a yes
"""
