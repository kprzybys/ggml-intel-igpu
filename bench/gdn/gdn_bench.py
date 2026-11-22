"""gen9blas_gated_delta_net vs a NumPy reference (ggml-cpu order): time per call and max error. Usage: gdn_bench.py H T [reps]"""
import ctypes as C, numpy as np, sys, time, os
lib = C.CDLL(os.path.expanduser('~/gen9-gdn/prefix/lib/libgen9blas.so'))
lib.gen9blas_error.restype = C.c_char_p
lib.gen9blas_alloc.restype = C.c_void_p; lib.gen9blas_alloc.argtypes = [C.c_size_t]
lib.gen9blas_init()
H, T = int(sys.argv[1]), int(sys.argv[2]); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
S, B, K = 128, 1, 1
usm = os.environ.get('USM') == '1'
def arr(n):
    if not usm: return np.zeros(n, np.float32)
    p = lib.gen9blas_alloc(n * 4); return np.ctypeslib.as_array(C.cast(p, C.POINTER(C.c_float)), (n,))
rng = np.random.default_rng(0)
q, k, v = arr(S*H*T), arr(S*H*T), arr(S*H*T)
for a in (q, k): x = rng.standard_normal((T, H, S)).astype(np.float32); x /= np.linalg.norm(x, axis=2, keepdims=True); a[:] = x.ravel()
v[:] = rng.uniform(-0.3, 5, S*H*T); g = arr(H*T); g[:] = rng.uniform(-20, -1e-4, H*T)
beta = arr(H*T); beta[:] = rng.uniform(0, 1, H*T); st = arr(S*S*H); st[:] = rng.uniform(-1, 1, S*S*H)
dst = arr(S*H*T + S*S*H)
I64 = C.c_int64 * 3; P = lambda a: a.ctypes.data_as(C.c_void_p)
qs = I64(S, S*H, S*H*T)
def call():
    r = lib.gen9blas_gated_delta_net(S, H, T, B, K, P(q), qs, H, 1, P(k), qs, H, 1, P(v), qs, P(g), P(beta), P(st), C.c_int64(S*S*H), P(dst), 1)
    if r: sys.exit(lib.gen9blas_error().decode())
call(); ts = []
for _ in range(reps): t0 = time.perf_counter(); call(); ts.append(time.perf_counter() - t0)
print(f"H {H} T {T}: {min(ts)*1e3:.3f} ms (median {sorted(ts)[len(ts)//2]*1e3:.3f})  usm={usm}")
if os.environ.get('CHECK') == '1':
    Q, Kk, V = q.reshape(T, H, S), k.reshape(T, H, S), v.reshape(T, H, S); G = g.reshape(T, H); Bt = beta.reshape(T, H)
    M = st.reshape(H, S, S).astype(np.float64).copy(); out = np.zeros((T, H, S))
    for t in range(T):
        M *= np.exp(G[t])[:, None, None]
        kv = np.einsum('hji,hi->hj', M, Kk[t]); d = (V[t] - kv) * Bt[t][:, None]
        M += d[:, :, None] * Kk[t][:, None, :]; out[t] = np.einsum('hji,hi->hj', M, Q[t]) / np.sqrt(S)
    o = dst[:S*H*T].reshape(T, H, S); print("max |err| out", np.abs(o - out).max(), "state", np.abs(dst[S*H*T:].reshape(H, S, S) - M).max(), "max |out|", np.abs(out).max())
