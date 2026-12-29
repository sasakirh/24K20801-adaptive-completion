"""Build the four real matrices of the paper in data/ from the original files (sources in the README).

python prepare_data.py channel                       fetches 13646 records of DICHASUS cf06 one by one (3.6 GB)
python prepare_data.py channel  dichasus-cf06.tfrecords     the same from a downloaded file
python prepare_data.py objects  coil-100.zip
python prepare_data.py pose     allasfamc.zip
python prepare_data.py clothing train-images-idx3-ubyte.gz"""
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
from pathlib import Path
import struct
import sys
import time
import urllib.request
import zipfile

import numpy as np

from lrmc.data import MATRIX_SHA256, crc, sha256


def sample(n, name, size=20000):
    return np.sort(np.random.default_rng(crc(f"p88 subset {name}")).choice(np.arange(n), size, replace=False))


def pool(images, f):
    n, h, w = images.shape
    return images.reshape(n, h // f, f, w // f, f).astype(np.float32).mean(axis=(2, 4)).reshape(n, -1)


# ---- Fashion-MNIST: 20000 training images, 2 x 2 block means ----
def clothing(path):
    with gzip.open(path) as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    return (pool(images[sample(len(images), "fashion")], 2) / 255.).T


# ---- COIL-100: 2048 of the 7200 images, grey, 8 x 8 block means ----
def objects(path):
    from PIL import Image
    archive = zipfile.ZipFile(path)
    names = sorted(n for n in archive.namelist() if n.lower().endswith(".png"))
    images = np.array([np.asarray(Image.open(io.BytesIO(archive.read(n))).convert("L"), np.float32) for n in names])
    x = (pool(images, 8) / 255.).T
    return x[:, np.sort(np.random.default_rng(127).choice(x.shape[1], 2048, replace=False))]


# ---- CMU motion capture: joint positions (cm) of 20000 frames, root translation and rotation removed ----
STEP = 16                         # every 16th frame of every trial
UNIT = 2.54 / .45                 # length unit of the ASF files in cm
UNUSED = ("root", "lhipjoint", "rhipjoint")


def rotation(ax, ay, az):
    (cx, cy, cz), (sx, sy, sz) = np.cos(np.deg2rad([ax, ay, az])), np.sin(np.deg2rad([ax, ay, az]))
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def skeleton(text):
    """Bones (direction, length, axis, degrees of freedom) in file order, and their parents."""
    bones, parent, section, bone = {}, {}, "", {}
    for t in (line.split() for line in text.splitlines()):
        if not t:
            continue
        if t[0].startswith(":"):
            section = t[0]
        elif section == ":bonedata":
            if t[0] == "begin":
                bone = dict(dof=[])
            elif t[0] == "end":
                bones[bone["name"]] = bone
            elif t[0] == "name":
                bone["name"] = t[1]
            elif t[0] == "direction":
                bone["direction"] = np.array([float(v) for v in t[1:4]])
            elif t[0] == "length":
                bone["length"] = float(t[1])
            elif t[0] == "axis":
                bone["axis"] = rotation(*[float(v) for v in t[1:4]])
            elif t[0] == "dof":
                bone["dof"] = t[1:]
        elif section == ":hierarchy" and t[0] not in ("begin", "end"):
            parent.update({c: t[0] for c in t[1:]})
    return bones, parent


def frames(text):
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if line.strip().isdigit()]
    ends = starts[1:] + [len(lines)]
    for a, b in list(zip(starts, ends))[::STEP]:
        yield {t[0]: [float(v) for v in t[1:]] for t in map(str.split, lines[a + 1:b]) if t}


def positions(bones, parent, frame):
    """Ends of all bones; a rotation is G = G_parent C R C' with the axis C of the bone and its angles R."""
    G, P, pending = {"root": np.eye(3)}, {"root": np.zeros(3)}, list(bones)
    while pending:
        rest = []
        for name in pending:
            up, b = parent[name], bones[name]
            if up not in G:
                rest.append(name)
                continue
            angle = dict(rx=0., ry=0., rz=0.)
            angle.update(zip(b["dof"], frame.get(name, [])))
            G[name] = G[up] @ b["axis"] @ rotation(angle["rx"], angle["ry"], angle["rz"]) @ b["axis"].T
            P[name] = P[up] + b["length"] * UNIT * (G[name] @ b["direction"])
        if len(rest) == len(pending):
            raise ValueError("incomplete hierarchy")
        pending = rest
    return P


def pose(path):
    archive = zipfile.ZipFile(path)
    base = lambda n: n.rsplit("/", 1)[-1]
    asf = {base(n).split(".")[0]: n for n in archive.namelist() if n.lower().endswith(".asf")}
    skeletons, out, channels, kept = {}, [], None, None
    for n in sorted(n for n in archive.namelist() if n.lower().endswith(".amc")):
        subject = base(n).split("_")[0]
        if subject not in asf:
            continue
        if subject not in skeletons:
            skeletons[subject] = skeleton(archive.read(asf[subject]).decode("latin-1"))
        bones, parent = skeletons[subject]
        names = [b for b in bones if b not in UNUSED]
        try:
            trial = list(frames(archive.read(n).decode("latin-1")))
            if not trial:
                continue
            keys = [b for b in trial[0] if b != "root"]
            if channels is None:
                channels, kept = keys, names
            if keys != channels or names != kept:                    # another set of bones
                continue
            for frame in trial:
                if 3 + sum(len(frame[b]) for b in channels) != 59:   # incomplete frame: the rest is not used
                    break
                P = positions(bones, parent, frame)
                out.append(np.concatenate([P[b] for b in names]))
        except (KeyError, ValueError) as failure:
            print(f"{n}: {failure!r}")
    out = np.array(out)
    print(f"{len(out)} frames")
    return out[sample(len(out), "cmuall")].T


# ---- DICHASUS cf06: channel amplitudes, 32 antennas x 4 subcarriers ----
URL = "https://darus.uni-stuttgart.de/api/access/datafile/290202"
RECORDS, PAYLOAD = 13646, 262606              # number of records and bytes of one record without 16 bytes of framing


def varint(buf, i):
    value = shift = 0
    while True:
        value |= (buf[i] & 127) << shift
        shift, i = shift + 7, i + 1
        if buf[i - 1] < 128:
            return value, i


def fields(buf):
    """(field number, value) of a protocol buffer message."""
    i = 0
    while i < len(buf):
        tag, i = varint(buf, i)
        kind = tag & 7
        if kind == 0:
            value, i = varint(buf, i)
        else:
            size, i = varint(buf, i) if kind == 2 else ({1: 8, 5: 4}[kind], i)
            value, i = buf[i:i + size], i + size
        yield tag >> 3, value


def amplitudes(record):
    """tf.train.Example -> feature "csi" -> TensorProto (antennas..., 1024 subcarriers, 2) -> amplitudes."""
    for _, features in fields(record):
        for _, entry in fields(features):
            item = dict(fields(entry))
            if item[1] == b"csi":
                tensor = item[2]
                for _ in range(2):                        # Feature -> BytesList -> serialized TensorProto
                    tensor = next(v for _, v in fields(tensor))
                parts = list(fields(tensor))
                kind = "<f8" if dict(parts).get(1) == 2 else "<f4"
                shape = [dict(fields(d)).get(1, 0) for f, s in parts if f == 2 for g, d in fields(s) if g == 2]
                csi = np.frombuffer(next(v for f, v in parts if f in (4, 5, 6)), kind).astype(np.float32)
                csi = csi.reshape(-1, *shape[-2:])[:, 64::256]
                return np.sqrt(csi[..., 0] ** 2 + csi[..., 1] ** 2).reshape(-1)
    raise ValueError("no channel in the record")


def fetch(i):
    size = PAYLOAD + 16
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={i * size}-{(i + 1) * size - 1}"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=90) as r:
                record = r.read()
            if len(record) == size:
                return record
        except OSError as failure:
            print(f"record {i}: {failure!r}")
        time.sleep(2 + 3 * attempt)
    raise OSError(f"record {i} could not be read")


def channel(path=None):
    def one(i):
        if path is None:
            record = fetch(i)
        else:
            with open(path, "rb") as f:
                f.seek(i * (PAYLOAD + 16))
                record = f.read(PAYLOAD + 16)
        if struct.unpack("<Q", record[:8])[0] != PAYLOAD:
            raise ValueError(f"unexpected length of record {i}")
        return amplitudes(record[12:12 + PAYLOAD])

    with ThreadPoolExecutor(8) as threads:
        return np.array(list(threads.map(one, range(RECORDS)))).T


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in MATRIX_SHA256:
        sys.exit(__doc__)
    name = sys.argv[1]
    x = np.ascontiguousarray(globals()[name](*sys.argv[2:]), dtype=np.float32)
    Path("data").mkdir(exist_ok=True)
    np.save(f"data/{name}.npy", x)
    same = sha256(x.astype(float)) == MATRIX_SHA256[name]
    print(f"data/{name}.npy: {x.shape[0]} x {x.shape[1]},", "identical to" if same else "DIFFERENT from", "the matrix of the paper")
