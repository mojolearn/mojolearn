"""Only lanes that require a training stack need a CPU-only installation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import identity_break as ib  # noqa: E402

# Its only members were the seven SambaStack lanes, removed with SambaStack (Andrew, 2026-12-01;
# docs/TOMBSTONES.md SAMBA): no lane needs a CPU-only installation now.


def test_no_lane_needs_a_cpu_only_installation():
    assert ib.GPU_INSTALL_CPU_NA == {}


def test_na_only_on_the_cpu_side_of_a_gpu_install(monkeypatch):
    monkeypatch.setattr(ib, "gpu_side_available", lambda ml: True)
    monkeypatch.setitem(ib.GPU_INSTALL_CPU_NA, "planted", "a planted training-stack lane")
    assert ib.gpu_install_na("planted", None, "cpu").startswith("n/a:gpu-install: ")
    assert ib.gpu_install_na("planted", None, "gpu") is None
    assert ib.gpu_install_na("transformer", None, "cpu") is None
    monkeypatch.setattr(ib, "gpu_side_available", lambda ml: False)
    assert ib.gpu_install_na("planted", None, "cpu") is None
