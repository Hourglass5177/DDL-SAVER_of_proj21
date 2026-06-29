
import vllm.platforms.interface as _vpi
_vpi.in_wsl = lambda: False
import vllm.utils.platform_utils as _pu
_pu.is_pin_memory_available.cache_clear()
_pu.is_uva_available.cache_clear()
