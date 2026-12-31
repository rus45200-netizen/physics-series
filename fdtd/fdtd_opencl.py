#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FDTD 2D на GPU: бенчмарк + честная сверка.
Снимок состояния до шага, эталон после — не наоборот.
Запуск: python fdtd_opencl.py
"""
import os, sys, time, ctypes as ct, numpy as np
home = os.path.expanduser("~")
lib = ct.CDLL(f"{home}/libGLES_mali.so", mode=ct.RTLD_GLOBAL)

vp, u32, i32 = ct.c_void_p, ct.c_uint, ct.c_int32
for fn in ["clCreateContext", "clCreateCommandQueue",
           "clCreateCommandQueueWithProperties", "clCreateBuffer",
           "clCreateProgramWithSource", "clCreateKernel"]:
    getattr(lib, fn).restype = vp
lib.clGetPlatformIDs.argtypes = [u32, ct.POINTER(vp), ct.POINTER(u32)]
lib.clGetDeviceIDs.argtypes = [vp, u32, u32, ct.POINTER(vp), ct.POINTER(u32)]
lib.clCreateContext.argtypes = [vp, u32, ct.POINTER(vp), vp, vp, ct.POINTER(i32)]
lib.clCreateCommandQueueWithProperties.argtypes = [vp, vp, vp, ct.POINTER(i32)]
lib.clCreateCommandQueue.argtypes = [vp, vp, ct.c_ulong, ct.POINTER(i32)]
lib.clCreateBuffer.argtypes = [vp, ct.c_ulong, ct.c_size_t, vp, ct.POINTER(i32)]
lib.clCreateProgramWithSource.argtypes = [vp, u32, ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_size_t), ct.POINTER(i32)]
lib.clBuildProgram.argtypes = [vp, u32, ct.POINTER(vp), ct.c_char_p, vp, vp]
lib.clGetProgramBuildInfo.argtypes = [vp, vp, u32, ct.c_size_t, vp, ct.POINTER(ct.c_size_t)]
lib.clCreateKernel.argtypes = [vp, ct.c_char_p, ct.POINTER(i32)]
lib.clSetKernelArg.argtypes = [vp, u32, ct.c_size_t, vp]
lib.clEnqueueNDRangeKernel.argtypes = [vp, vp, u32, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t), u32, vp, vp]
lib.clEnqueueWriteBuffer.argtypes = [vp, vp, u32, ct.c_size_t, ct.c_size_t, vp, u32, vp, vp]
lib.clEnqueueReadBuffer.argtypes = [vp, vp, u32, ct.c_size_t, ct.c_size_t, vp, u32, vp, vp]
lib.clFinish.argtypes = [vp]

def chk(err, what):
    if err.value != 0:
        raise RuntimeError(f"{what}: код {err.value}")

plat, n, err = vp(), u32(), i32()
lib.clGetPlatformIDs(8, ct.byref(plat), ct.byref(n))
dev, dn = vp(), u32()
lib.clGetDeviceIDs(plat, 0xFFFFFFFF, 8, ct.byref(dev), ct.byref(dn))
props = (vp * 3)(0x1084, plat.value, None)
ctx = vp(lib.clCreateContext(props, 1, ct.byref(dev), None, None, ct.byref(err)))
chk(err, "context")
try:
    q = vp(lib.clCreateCommandQueueWithProperties(ctx, dev, None, ct.byref(err)))
except AttributeError:
    q = vp(lib.clCreateCommandQueue(ctx, dev, 0, ct.byref(err)))
chk(err, "queue")
print("конвейер готов")

NX = NY = 4096
CELLS = NX * NY
c1, c2 = np.float32(0.98), np.float32(0.25)
ez = np.random.rand(NY, NX).astype(np.float32)
hx = np.random.rand(NY, NX).astype(np.float32)
hy = np.random.rand(NY, NX).astype(np.float32)

def mkbuf(arr):
    h = vp(lib.clCreateBuffer(ctx, 1, arr.nbytes, None, ct.byref(err)))
    chk(err, "buffer")
    lib.clEnqueueWriteBuffer(q, h, 0, 0, arr.nbytes, ct.c_void_p(arr.ctypes.data), 0, None, None)
    return h
dez, dhx, dhy = mkbuf(ez), mkbuf(hx), mkbuf(hy)
lib.clFinish(q)
print("буферы залиты:", CELLS, "ячеек")

src = (b"__kernel void fdtd_step(__global float* ez, __global const float* hx,"
       b" __global const float* hy, const int nx, const int ny,"
       b" const float c1, const float c2)"
       b"{ int x = get_global_id(0); int y = get_global_id(1);"
       b"  if (x == 0 || y == 0 || x >= nx-1 || y >= ny-1) return;"
       b"  int i = y*nx + x;"
       b"  ez[i] = c1*ez[i] + c2*((hy[i] - hy[i-1]) - (hx[i] - hx[i-nx])); }")
sarr = (ct.c_char_p * 1)(src)
slen = ct.c_size_t(len(src))
prg = vp(lib.clCreateProgramWithSource(ctx, 1, sarr, ct.byref(slen), ct.byref(err)))
chk(err, "program")
lib.clBuildProgram(prg, 1, ct.byref(dev), None, None, None)
if err.value != 0:
    log = ct.create_string_buffer(4096); ln = ct.c_size_t(4096)
    lib.clGetProgramBuildInfo(prg, dev, 0x1183, 4096, log, ct.byref(ln))
    print("build FAIL:\n", log.value.decode(errors="replace")[:1500]); sys.exit(1)
kern = vp(lib.clCreateKernel(prg, b"fdtd_step", ct.byref(err)))
chk(err, "kernel")
for i, h in enumerate((dez, dhx, dhy)):
    lib.clSetKernelArg(kern, i, 8, ct.byref(h))
nx_a, ny_a = ct.c_int(NX), ct.c_int(NY)
c1_a, c2_a = ct.c_float(c1), ct.c_float(c2)
for i, a in [(3, nx_a), (4, ny_a), (5, c1_a), (6, c2_a)]:
    lib.clSetKernelArg(kern, i, ct.sizeof(a), ct.byref(a))

g = (ct.c_size_t * 2)(NX, NY)
l = (ct.c_size_t * 2)(16, 16)
for _ in range(3):
    lib.clEnqueueNDRangeKernel(q, kern, 2, None, g, l, 0, None, None)
lib.clFinish(q)

STEPS = 20
t0 = time.perf_counter()
for _ in range(STEPS):
    lib.clEnqueueNDRangeKernel(q, kern, 2, None, g, l, 0, None, None)
lib.clFinish(q)
dt = (time.perf_counter() - t0) / STEPS
rate = CELLS / dt / 1e6
bw16 = 16 * CELLS / dt / 1e9
print(f"шаг FDTD: {dt*1000:.1f} мс -> {rate:.0f} млн яч/с (эффективная полоса {bw16:.1f} ГБ/с)")
print(f"сравнение: numpy на CPU — 145 млн яч/с; ускорение x{rate/145:.1f}")

# ЧЕСТНАЯ сверка: снимок ДО, шаг, эталон ПОСЛЕ
def read(h, arr):
    lib.clEnqueueReadBuffer(q, h, 1, 0, arr.nbytes, ct.c_void_p(arr.ctypes.data), 0, None, None)
lib.clFinish(q)
read(dez, ez); read(dhx, hx); read(dhy, hy)
lib.clFinish(q)
ez0, hx0, hy0 = ez.copy(), hx.copy(), hy.copy()
lib.clEnqueueNDRangeKernel(q, kern, 2, None, g, l, 0, None, None)
lib.clFinish(q)
read(dez, ez); lib.clFinish(q)
ref = c1*ez0 + c2*((hy0 - np.roll(hy0, 1, axis=1)) - (hx0 - np.roll(hx0, 1, axis=0)))
diff = np.abs(ez[2:-2, 2:-2] - ref[2:-2, 2:-2]).max()
print(f"сверка с numpy (снимок до/после): макс. расхождение {diff:.2e} ({'сходится' if diff < 1e-3 else 'РАСХОЖДЕНИЕ!'})")
