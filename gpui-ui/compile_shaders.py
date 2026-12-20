"""Compile gpui_renderer_d3d11's shaders.hlsl to .cso with Windows' own d3dcompiler_47.dll (no SDK / fxc).

Usage: python compile_shaders.py <path to shaders.hlsl> <out dir>; then build with GPUI_SHADERS_DIR=<out dir>.
Same entry points and profiles as the crate's build.rs (`{module}_{vertex|fragment}`, vs_4_1 / ps_4_1, /O3).
"""
import ctypes, sys
from ctypes import POINTER, byref, c_char_p, c_size_t, c_uint, c_void_p
from pathlib import Path

MODULES = ["quad", "opaque_quad", "shadow", "path_tile", "underline", "monochrome_sprite", "subpixel_sprite", "polychrome_sprite"]
STAGES = [("vertex", "vs"), ("fragment", "ps")]
OPT3 = 1 << 15  # D3DCOMPILE_OPTIMIZATION_LEVEL3

d3d = ctypes.WinDLL("d3dcompiler_47.dll")
D3DCompile = d3d.D3DCompile
D3DCompile.argtypes = [c_void_p, c_size_t, c_char_p, c_void_p, c_void_p, c_char_p, c_char_p, c_uint, c_uint, POINTER(c_void_p), POINTER(c_void_p)]
D3DCompile.restype = ctypes.c_long


def blob(ptr):
    """ID3DBlob: vtable [QI, AddRef, Release, GetBufferPointer, GetBufferSize]."""
    vt = ctypes.cast(ctypes.cast(ptr, POINTER(c_void_p))[0], POINTER(c_void_p))
    get_ptr = ctypes.WINFUNCTYPE(c_void_p, c_void_p)(vt[3])
    get_size = ctypes.WINFUNCTYPE(c_size_t, c_void_p)(vt[4])
    return ctypes.string_at(get_ptr(ptr), get_size(ptr))


def main(src, out):
    code = Path(src).read_bytes()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for m in MODULES:
        for entry, suffix in STAGES:
            shader, err = c_void_p(), c_void_p()
            hr = D3DCompile(code, len(code), src.encode(), None, None, f"{m}_{entry}".encode(), f"{suffix}_4_1".encode(), OPT3, 0, byref(shader), byref(err))
            if hr != 0:
                sys.exit(f"{m}_{entry}: {hex(hr & 0xFFFFFFFF)}\n{blob(err).decode(errors='replace') if err else ''}")
            (out / f"{m}_{suffix}.cso").write_bytes(blob(shader))
    print(f"{len(MODULES) * 2} shaders -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
