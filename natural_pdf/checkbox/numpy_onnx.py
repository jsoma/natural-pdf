"""Minimal pure-numpy ONNX runner, used when onnxruntime is not installed.

Covers the 14 op types used by the YOLO12n checkbox detector:
Conv, Mul, Sigmoid, Transpose, Reshape, Add, Concat, MatMul, Split, Softmax,
Resize (nearest), Slice, Sub, Div. It is not a general ONNX runtime: it
ignores opset versions and operator domains, so callers must only run the
model files listed in NUMPY_VERIFIED_SHA256. Dependency: numpy only.

    session = NumpySession("model.onnx")   # same calls the detector makes on onnxruntime
    (y,) = session.run(None, {"images": x})
"""

from __future__ import annotations

import hashlib

import numpy as np

# Model files checked against onnxruntime (same detections on test pages).
NUMPY_VERIFIED_SHA256 = frozenset(
    {
        # wendys-llc/checkbox-detector, revision v2, checkbox_yolo12n.onnx
        "009bc514cfed35bb20699530269ca1ed16dadf1a972b1cbb22a4d3958fee4c44",
    }
)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Protobuf wire-format decoding (just enough for ModelProto)
# --------------------------------------------------------------------------


def _varint(buf, pos):
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def _fields(buf):
    """Decode one message into {field_number: [values]}.

    Varints come back as int, length-delimited fields as memoryview,
    32-bit fields as 4-byte memoryview. 64-bit fixed fields are not needed.
    """
    buf = memoryview(buf)
    out, pos = {}, 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        num, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
        elif wire == 2:
            n, pos = _varint(buf, pos)
            val, pos = buf[pos : pos + n], pos + n
        elif wire == 5:
            val, pos = buf[pos : pos + 4], pos + 4
        elif wire == 1:
            val, pos = buf[pos : pos + 8], pos + 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        out.setdefault(num, []).append(val)
    return out


def _ints(vals):
    """Repeated int64: either individual varints or packed blobs."""
    res = []
    for v in vals:
        if isinstance(v, int):
            res.append(v)
        else:
            pos = 0
            while pos < len(v):
                x, pos = _varint(v, pos)
                res.append(x)
    return [x - (1 << 64) if x >= 1 << 63 else x for x in res]


def _floats(vals):
    return [float(x) for v in vals for x in np.frombuffer(v, "<f4")]


def _str(f, num, default=""):
    return bytes(f[num][0]).decode() if num in f else default


_DTYPES = {
    1: np.float32,
    2: np.uint8,
    3: np.int8,
    6: np.int32,
    7: np.int64,
    9: np.bool_,
    10: np.float16,
    11: np.float64,
}


def _tensor(buf):
    # TensorProto: dims=1, data_type=2, float_data=4, int32_data=5,
    # int64_data=7, name=8, raw_data=9, double_data=10
    f = _fields(buf)
    dims = _ints(f.get(1, []))
    dtype = _DTYPES[f[2][0]]
    if 9 in f:
        arr = np.frombuffer(f[9][0], dtype=np.dtype(dtype).newbyteorder("<"))
    elif 4 in f:
        arr = np.array(_floats(f[4]), dtype=dtype)
    elif 7 in f or 5 in f:
        arr = np.array(_ints(f.get(7, []) + f.get(5, [])), dtype=dtype)
    elif 10 in f:
        arr = np.concatenate([np.frombuffer(v, "<f8") for v in f[10]]).astype(dtype)
    else:
        arr = np.zeros(0, dtype)
    return _str(f, 8), arr.astype(dtype, copy=True).reshape(dims)


def _attribute(buf):
    # AttributeProto: name=1, f=2, i=3, s=4, t=5, floats=7, ints=8, type=20
    f = _fields(buf)
    kind = f.get(20, [0])[0]
    if kind == 1:
        val = _floats(f[2])[0]
    elif kind == 2:
        val = _ints(f[3])[0]
    elif kind == 3:
        val = bytes(f[4][0]).decode()
    elif kind == 4:
        val = _tensor(f[5][0])[1]
    elif kind == 6:
        val = _floats(f.get(7, []))
    elif kind == 7:
        val = _ints(f.get(8, []))
    else:
        raise ValueError(f"unsupported attribute type {kind}")
    return _str(f, 1), val


def _node(buf):
    # NodeProto: input=1, output=2, name=3, op_type=4, attribute=5
    f = _fields(buf)
    return (
        _str(f, 4),
        [bytes(v).decode() for v in f.get(1, [])],
        [bytes(v).decode() for v in f.get(2, [])],
        dict(_attribute(a) for a in f.get(5, [])),
    )


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------

_CHUNK_BYTES = 64 << 20  # cap on one im2col buffer


def _conv(
    x,
    w,
    b=None,
    *,
    group=1,
    strides=(1, 1),
    pads=(0, 0, 0, 0),
    dilations=(1, 1),
    kernel_shape=None,
    auto_pad="NOTSET",
):
    if auto_pad not in ("NOTSET", "VALID"):
        raise NotImplementedError(f"Conv auto_pad={auto_pad}")
    n, c, h, wd = x.shape
    o, cg, kh, kw = w.shape
    sh, sw = strides
    dh, dw = dilations
    xp = np.pad(x, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])))
    ho = (h + pads[0] + pads[2] - dh * (kh - 1) - 1) // sh + 1
    wo = (wd + pads[1] + pads[3] - dw * (kw - 1) - 1) // sw + 1

    def tap(img, i, j, r0, r1):
        # rows r0:r1 of the output, kernel tap (i, j): shape (C, r1-r0, wo)
        return img[
            :,
            i * dh + r0 * sh : i * dh + (r1 - 1) * sh + 1 : sh,
            j * dw : j * dw + (wo - 1) * sw + 1 : sw,
        ]

    y = np.empty((n, o, ho, wo), dtype=np.float32)
    for bi in range(n):
        img = xp[bi]
        if group == 1 and kh == kw == 1 and sh == sw == 1:
            y[bi] = (w.reshape(o, c) @ img.reshape(c, -1)).reshape(o, ho, wo)
        elif group == 1:
            # im2col + one GEMM per chunk of output rows
            w2 = w.reshape(o, c * kh * kw)
            rows = max(1, _CHUNK_BYTES // (4 * c * kh * kw * wo))
            for r0 in range(0, ho, rows):
                r1 = min(ho, r0 + rows)
                col = np.empty((c, kh, kw, r1 - r0, wo), dtype=np.float32)
                for i in range(kh):
                    for j in range(kw):
                        col[:, i, j] = tap(img, i, j, r0, r1)
                y[bi, :, r0:r1] = (w2 @ col.reshape(c * kh * kw, -1)).reshape(o, r1 - r0, wo)
        elif group == c == o:
            # depthwise: shift-and-accumulate over kernel taps
            acc = np.zeros((c, ho, wo), dtype=np.float32)
            for i in range(kh):
                for j in range(kw):
                    acc += tap(img, i, j, 0, ho) * w[:, 0, i, j, None, None]
            y[bi] = acc
        else:
            og = o // group
            for g in range(group):
                y[bi : bi + 1, g * og : (g + 1) * og] = _conv(
                    x[bi : bi + 1, g * cg : (g + 1) * cg],
                    w[g * og : (g + 1) * og],
                    strides=strides,
                    pads=pads,
                    dilations=dilations,
                )
    if b is not None:
        y += b.reshape(1, -1, 1, 1)
    return y


def _reshape(x, shape, allowzero=0):
    shape = [int(s) for s in shape]
    if not allowzero:
        shape = [x.shape[i] if s == 0 else s for i, s in enumerate(shape)]
    return x.reshape(shape)


def _split(x, split=None, *, axis=0, num_outputs=None, _n=None):
    if split is None:
        k = num_outputs or _n
        size = -(-x.shape[axis] // k)
        split = [min(size, x.shape[axis] - i * size) for i in range(k)]
    return np.split(x, np.cumsum(split)[:-1], axis=axis)


def _slice(x, starts, ends, axes=None, steps=None):
    axes = range(len(starts)) if axes is None else axes
    steps = [1] * len(starts) if steps is None else steps
    idx = [slice(None)] * x.ndim
    for s, e, a, st in zip(starts, ends, axes, steps):
        idx[int(a)] = slice(int(s), int(e), int(st))
    return x[tuple(idx)]


def _resize(
    x,
    roi=None,
    scales=None,
    sizes=None,
    *,
    mode="nearest",
    coordinate_transformation_mode="half_pixel",
    nearest_mode="round_prefer_floor",
    **_,
):
    if (mode, coordinate_transformation_mode, nearest_mode) != ("nearest", "asymmetric", "floor"):
        raise NotImplementedError(f"Resize {mode}/{coordinate_transformation_mode}/{nearest_mode}")
    if sizes is not None and sizes.size:
        out = [int(s) for s in sizes]
        scales = [o / i for o, i in zip(out, x.shape)]
    else:
        out = [int(np.floor(d * s)) for d, s in zip(x.shape, scales)]
    for ax, (n_out, s) in enumerate(zip(out, scales)):
        if n_out != x.shape[ax]:
            src = np.minimum(np.floor(np.arange(n_out) / s).astype(np.int64), x.shape[ax] - 1)
            x = np.take(x, src, axis=ax)
    return x


def _sigmoid(x):
    y = np.negative(x)
    with np.errstate(over="ignore"):  # exp overflows to inf for large -x; 1/(1+inf) is 0
        np.exp(y, out=y)
    y += 1
    return np.reciprocal(y, out=y)


def _softmax(x, axis=-1):
    y = x - x.max(axis=axis, keepdims=True)
    np.exp(y, out=y)
    y /= y.sum(axis=axis, keepdims=True)
    return y


_OPS = {
    "Conv": _conv,
    "Add": np.add,
    "Sub": np.subtract,
    "Mul": np.multiply,
    "Div": np.divide,
    "MatMul": np.matmul,
    "Sigmoid": _sigmoid,
    "Transpose": lambda x, perm=None: np.transpose(x, perm),
    "Reshape": _reshape,
    "Concat": lambda *xs, axis: np.concatenate(xs, axis=axis),
    "Split": _split,
    "Slice": _slice,
    "Softmax": _softmax,
    "Resize": _resize,
}

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


class Model:
    def __init__(self, nodes, weights, inputs, outputs, input_shapes=None, metadata=None):
        self.nodes, self.weights = nodes, weights
        self.input_names, self.output_names = inputs, outputs
        self.input_shapes = input_shapes or {}
        self.metadata = metadata or {}
        unknown = {n[0] for n in nodes} - _OPS.keys()
        if unknown:
            raise NotImplementedError(f"unsupported ops: {sorted(unknown)}")
        # last node index that reads each value, so intermediates can be freed early
        self._last_use = {}
        for k, (_, ins, _, _) in enumerate(nodes):
            for name in ins:
                self._last_use[name] = k

    def run(self, feed: dict) -> list:
        env = dict(self.weights)
        env.update({k: np.asarray(v, dtype=np.float32) for k, v in feed.items()})
        keep = set(self.output_names) | set(self.weights)
        for k, (op, ins, outs, attrs) in enumerate(self.nodes):
            args = [env[n] if n else None for n in ins]
            if op == "Split":
                attrs = {**attrs, "_n": len(outs)}
            res = _OPS[op](*args, **attrs)
            res = res if isinstance(res, (list, tuple)) else [res]
            for name, val in zip(outs, res):
                env[name] = val
            for name in ins:
                if self._last_use.get(name) == k and name not in keep:
                    env.pop(name, None)
        return [env[n] for n in self.output_names]


def _value_info(buf):
    """ValueInfoProto -> (name, shape); unknown dims come back as their name or None."""
    # ValueInfoProto: name=1, type=2; TypeProto.tensor_type=1; tensor shape=2;
    # TensorShapeProto.dim=1; Dimension: dim_value=1, dim_param=2
    f = _fields(buf)
    shape = []
    try:
        tensor = _fields(_fields(f[2][0])[1][0])
        for d in _fields(tensor[2][0]).get(1, []):
            dim = _fields(d)
            shape.append(dim[1][0] if 1 in dim else _str(dim, 2) or None)
    except (KeyError, IndexError):
        shape = None
    return _str(f, 1), shape


def load(path) -> Model:
    with open(path, "rb") as fh:
        model = _fields(fh.read())
    graph = _fields(model[7][0])  # ModelProto.graph = 7
    # GraphProto: node=1, initializer=5, input=11, output=12
    weights = dict(_tensor(t) for t in graph.get(5, []))
    nodes = [_node(n) for n in graph.get(1, [])]
    graph_inputs = [_value_info(v) for v in graph.get(11, [])]
    inputs = [name for name, _ in graph_inputs if name not in weights]
    outputs = [name for name, _ in (_value_info(v) for v in graph.get(12, []))]
    # ModelProto.metadata_props = 14; StringStringEntryProto: key=1, value=2
    metadata = {}
    for entry in model.get(14, []):
        e = _fields(entry)
        metadata[_str(e, 1)] = _str(e, 2)
    return Model(nodes, weights, inputs, outputs, dict(graph_inputs), metadata)


class _Arg:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class _Meta:
    def __init__(self, custom_metadata_map):
        self.custom_metadata_map = custom_metadata_map


class NumpySession:
    """The subset of onnxruntime.InferenceSession the checkbox detector uses."""

    def __init__(self, path):
        self._model = load(path)

    def get_inputs(self):
        m = self._model
        return [_Arg(n, m.input_shapes.get(n)) for n in m.input_names]

    def get_modelmeta(self):
        return _Meta(dict(self._model.metadata))

    def run(self, output_names, feed):
        outputs = self._model.run(feed)
        if output_names is None:
            return outputs
        by_name = dict(zip(self._model.output_names, outputs))
        return [by_name[n] for n in output_names]
