"""Minimal protobuf editing (no onnx package) to expose the global-average-pool output of an ONNX
classifier as an extra graph output, so that onnxruntime returns penultimate-layer features."""
import sys


def rvarint(b, i):
    s = 0; r = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7F) << s; s += 7
        if c < 0x80: return r, i


def wvarint(v):
    o = bytearray()
    while True:
        c = v & 0x7F; v >>= 7
        if v: o.append(c | 0x80)
        else: o.append(c); return bytes(o)


def fields(b):
    i = 0
    while i < len(b):
        key, i = rvarint(b, i); fn, wt = key >> 3, key & 7; st = i
        if wt == 0: _, i = rvarint(b, i)
        elif wt == 1: i += 8
        elif wt == 5: i += 4
        elif wt == 2:
            ln, i = rvarint(b, i); st = i; i += ln
        else: raise ValueError(wt)
        yield fn, wt, st, i


def nodes(graph):
    out = []
    for fn, wt, s, e in fields(graph):
        if fn == 1:  # NodeProto
            n = graph[s:e]; outs, op = [], None
            for f2, w2, s2, e2 in fields(n):
                if f2 == 2: outs.append(n[s2:e2].decode())
                if f2 == 4: op = n[s2:e2].decode()
            out.append((op, outs))
    return out


def add_output(model_bytes, tensor_name):
    out = bytearray(); done = False
    for fn, wt, s, e in fields(model_bytes):
        key_start = s
        if fn == 7 and wt == 2:
            g = bytes(model_bytes[s:e])
            vi = b"\x0a" + wvarint(len(tensor_name.encode())) + tensor_name.encode()  # ValueInfoProto.name
            g2 = g + b"\x62" + wvarint(len(vi)) + vi  # field 12, wire type 2
            out += b"\x3a" + wvarint(len(g2)) + g2; done = True
        else:
            # re-emit original bytes of this field: find header start by re-encoding
            if wt == 2:
                out += wvarint((fn << 3) | wt) + wvarint(e - s) + model_bytes[s:e]
            elif wt == 0:
                v, _ = rvarint(model_bytes, s); out += wvarint((fn << 3) | wt) + wvarint(v)
            elif wt == 1: out += wvarint((fn << 3) | wt) + model_bytes[s:e]
            elif wt == 5: out += wvarint((fn << 3) | wt) + model_bytes[s:e]
    assert done
    return bytes(out)


def graph_of(model_bytes):
    for fn, wt, s, e in fields(model_bytes):
        if fn == 7: return bytes(model_bytes[s:e])


if __name__ == "__main__":
    b = open(sys.argv[1], "rb").read()
    for op, outs in nodes(graph_of(b))[-8:]:
        print(op, outs)
